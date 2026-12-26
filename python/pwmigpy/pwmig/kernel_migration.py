"""Signed finite-frequency boundary imaging with shared volume uncertainty."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_matrix, diags, hstack, issparse, vstack
from scipy.sparse.linalg import lsqr


@dataclass(frozen=True)
class KernelImage:
    """Signed boundary sensitivity, diagonal Hessian, and diagnostic ratio."""

    gradient: np.ndarray
    illumination: np.ndarray
    step: np.ndarray


@dataclass(frozen=True)
class KernelTerms:
    """Additive normal-equation blocks for one common, prior-scaled model."""

    model_id: str
    gradient: np.ndarray
    illumination: np.ndarray
    cross: csr_matrix
    volume_normal: np.ndarray
    volume_gradient: np.ndarray

    def merge(self, other):
        """Combine independent measurement blocks before volume elimination."""
        if self.model_id != other.model_id or self.cross.shape != other.cross.shape:
            raise ValueError("kernel blocks require the same model basis and order")
        return KernelTerms(
            self.model_id,
            self.gradient + other.gradient,
            self.illumination + other.illumination,
            self.cross + other.cross,
            self.volume_normal + other.volume_normal,
            self.volume_gradient + other.volume_gradient,
        )

    def image(self):
        """Marginalize shared volume parameters with a standard normal prior."""
        gradient = self.gradient.copy()
        illumination = self.illumination.copy()
        if self.cross.shape[1]:
            lower = cholesky(
                self.volume_normal + np.eye(self.cross.shape[1]), lower=True
            )
            projected_rhs = solve_triangular(lower, self.volume_gradient, lower=True)
            for start in range(0, len(gradient), 256):
                section = slice(start, start + 256)
                projected_columns = solve_triangular(
                    lower, self.cross[section].T.toarray(), lower=True
                )
                gradient[section] -= projected_columns.T @ projected_rhs
                illumination[section] -= (projected_columns**2).sum(axis=0)
        np.maximum(illumination, 0, out=illumination)
        step = np.divide(
            gradient,
            illumination,
            out=np.full_like(gradient, np.nan),
            where=illumination > 0,
        )
        return KernelImage(gradient, illumination, step)


def _whiten_matrix(values, weights):
    if not issparse(values):
        values = np.asarray(values)
    if values.dtype.kind not in "fiu" or values.ndim != 2:
        raise ValueError("Jacobians must be real matrices")
    matrix = csr_matrix(values, dtype=float, copy=True)
    if matrix.shape[0] != weights.size:
        raise ValueError("each Jacobian row must match one residual measurement")
    matrix.sum_duplicates()
    # Scale only the private CSR values. Going through COO duplicates the
    # row and column buffers for every nonzero in a large event block.
    if not np.all(weights == 1.0):
        matrix.data *= np.repeat(weights, np.diff(matrix.indptr))
    return matrix


def kernel_terms(boundary, residual, noise_std, *, model_id, volume=None):
    """Create reducible terms from signed RF measurement derivatives.

    Supply measurement-by-parameter Jacobians in common prior-scaled
    bases, observed-minus-reference residuals, and positive standard
    deviations for independent errors. Use the same model_id for a fixed
    reference, ordering, physical units, and prior scales. For each compact
    shared volume basis, construct its dense normal block. Use an explicit
    zero volume block for an event with no volume sensitivity if other
    events in the reduction use volume columns.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("a nonempty model_id is required")
    h, v, observation = _whiten(boundary, residual, noise_std, volume)
    cross = (h.T @ v).tocsr()
    gradient = h.T @ observation
    illumination = np.asarray(h.power(2).sum(axis=0)).ravel()
    volume_normal = (v.T @ v).toarray()
    volume_gradient = v.T @ observation
    if not all(
        np.isfinite(x).all()
        for x in (gradient, illumination, cross.data, volume_normal, volume_gradient)
    ):
        raise ValueError("nonfinite normal-equation terms after whitening")
    return KernelTerms(
        model_id, gradient, illumination, cross, volume_normal, volume_gradient
    )


def _whiten(boundary, residual, noise_std, volume):
    residual = np.asarray(residual)
    noise_std = np.asarray(noise_std)
    if (
        residual.ndim != 1
        or noise_std.shape != residual.shape
        or not residual.size
        or residual.dtype.kind not in "fiu"
        or noise_std.dtype.kind not in "fiu"
        or not np.isfinite(residual).all()
        or not np.isfinite(noise_std).all()
        or np.any(noise_std <= 0)
    ):
        raise ValueError("supply finite real residuals and positive noise scales")
    whitening = 1.0 / noise_std.astype(float, copy=False)
    observation = residual * whitening
    h = _whiten_matrix(boundary, whitening)
    if not h.shape[1]:
        raise ValueError("at least one boundary parameter is required")
    v = (
        csr_matrix((len(observation), 0))
        if volume is None
        else _whiten_matrix(volume, whitening)
    )
    if not all(np.isfinite(x).all() for x in (h.data, v.data, observation)):
        raise ValueError("nonfinite measurement values after whitening")
    return h, v, observation


@dataclass(frozen=True)
class KernelUpdate:
    """Joint update in the supplied model basis and weighted convergence metrics."""

    boundary: np.ndarray
    volume: np.ndarray
    iterations: int
    stop_code: int
    data_residual_norm: float
    normal_residual_norm: float


def solve_kernel_update(
    boundary,
    residual,
    noise_std,
    *,
    damping,
    volume=None,
    atol=1e-7,
    btol=1e-7,
    maxiter=None,
):
    """Fit signed RF derivatives using a sparse, damped joint LSQR solve.

    Minimize the sum of the squared noise-whitened data residual,
    damping**2 times the squared boundary update norm, and the squared
    volume update norm. Supply all events in one shared model basis and
    scale volume columns to a unit Gaussian prior. Update coefficients
    retain the coordinates implicit in the supplied Jacobians. Use derivatives
    of the predicted RF with observed-minus-reference residuals. Each
    boundary column represents the response to a positive model increment.
    """
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("boundary damping must be finite and positive")
    if any(not np.isfinite(tol) or tol <= 0 for tol in (atol, btol)):
        raise ValueError("LSQR tolerances must be finite and positive")
    if maxiter is not None and (
        not isinstance(maxiter, (int, np.integer)) or maxiter <= 0
    ):
        raise ValueError("maxiter must be a positive integer")
    h, v, observation = _whiten(boundary, residual, noise_std, volume)
    n_boundary = h.shape[1]
    n_volume = v.shape[1]
    if n_volume:
        joint = hstack((h, v), format="csr")
        penalty = diags(
            np.r_[np.full(n_boundary, damping), np.ones(n_volume)], format="csr"
        )
        operator = vstack((joint, penalty), format="csr")
        rhs = np.r_[observation, np.zeros(joint.shape[1])]
        damp = 0.0
    else:
        joint = operator = h
        rhs = observation
        damp = damping
    result = lsqr(operator, rhs, damp=damp, atol=atol, btol=btol, iter_lim=maxiter)
    update, stop, iterations = result[:3]
    if stop not in (0, 1, 2, 4, 5) or not np.isfinite(update).all():
        raise RuntimeError(
            f"kernel LSQR failed after {iterations} iterations (stop {stop})"
        )
    data_residual = float(np.linalg.norm(joint @ update - observation))
    normal_residual = float(result[7])
    if not np.isfinite([data_residual, normal_residual]).all():
        raise RuntimeError("kernel LSQR returned nonfinite residual norms")
    return KernelUpdate(
        update[:n_boundary],
        update[n_boundary:],
        iterations,
        stop,
        data_residual,
        normal_residual,
    )


class SpatialPredictionScore(NamedTuple):
    """Centered RF energy gain and geographic-cluster spread, both unitless."""

    gain: float
    spread: float


def spatial_prediction_score(observed, predicted, blocks, *, noise_std=1.0):
    """Score lateral RF changes on an independent observation geometry.

    Supply unwhitened arrays of shape (stations, samples) or (stations,
    bands, samples), positive broadcastable noise standard deviations, and
    one integer or nonempty string cluster ID per station. A score of one
    means a perfect spatial prediction and negative values indicate increased
    centered error. Zero gain and spread report no evidence if the weighted
    observations have no resolvable spatial contrast.
    """
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    if (
        observed.ndim not in (2, 3)
        or observed.shape != predicted.shape
        or not observed.size
    ):
        raise ValueError(
            "observed and predicted RF arrays must have matching 2-D or 3-D shapes"
        )
    noise = np.broadcast_to(np.asarray(noise_std), observed.shape)
    if any(x.dtype.kind not in "fiu" for x in (observed, predicted, noise)):
        raise ValueError("RF values and noise scales must be real")
    with np.errstate(over="ignore"):
        observed, predicted, noise = (
            values.astype(float, copy=False) for values in (observed, predicted, noise)
        )
    if not all(np.isfinite(x).all() for x in (observed, predicted, noise)) or np.any(
        noise <= 0
    ):
        raise ValueError("expected finite RF data and finite positive noise scales")

    blocks = np.asarray(blocks)
    if (
        blocks.shape != (len(observed),)
        or blocks.dtype.kind not in "iuUS"
        or (
            blocks.dtype.kind in "US"
            and np.any(np.char.str_len(np.char.strip(blocks)) == 0)
        )
    ):
        raise ValueError(
            "supply an integer or nonempty string cluster ID for each station"
        )
    labels, cluster = np.unique(blocks, return_inverse=True)
    n_blocks = len(labels)
    if n_blocks < 2:
        raise ValueError("at least two geographic clusters are required")

    observed_scale = np.max(np.abs(observed))
    if observed_scale == 0:
        return SpatialPredictionScore(0.0, 0.0)

    # Normalize inverse variances separately at each lag for stable means.
    # Whiten with a single common noise factor to retain relative lag weights.
    weights = (noise.min(axis=0) / noise) ** 2
    whitening = noise.min() / noise
    weight_sum = weights.sum(axis=0)

    def center(values):
        normalized = values / observed_scale
        delta = normalized - normalized[0]
        mean_delta = np.sum(weights * delta, axis=0) / weight_sum
        return (delta - mean_delta) * whitening

    obs = center(observed)
    obs_norm = np.linalg.norm(obs)
    uncentered_norm = np.linalg.norm((observed / observed_scale) * whitening)
    if obs_norm <= 8 * np.finfo(float).eps * uncentered_norm:
        return SpatialPredictionScore(0.0, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        obs = (obs / obs_norm).reshape(len(observed), -1)
        pred = (center(predicted) / obs_norm).reshape(len(observed), -1)
        station_gain = np.sum((2 * obs - pred) * pred, axis=1)
        station_norm = np.sum(obs**2, axis=1)
        energy = station_norm.sum()
        gain = station_gain.sum() / energy
        cluster_gain = np.bincount(cluster, weights=station_gain - gain * station_norm)
        spread = (
            np.sqrt(n_blocks / (n_blocks - 1)) * np.linalg.norm(cluster_gain) / energy
        )
    if not np.isfinite([gain, spread]).all():
        raise ValueError("spatial prediction score exceeds numerical range")
    return SpatialPredictionScore(float(gain), float(spread))
