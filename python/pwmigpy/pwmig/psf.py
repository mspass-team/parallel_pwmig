"""Signed depth estimates using calibrated migrated impulse responses."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthPSFFit:
    """Fit of a single reflector within the supplied depth search interval."""

    depth: float
    amplitude: float
    correlation: float


def fit_depth_psf(observed, point_spread, depths, weights=None):
    """Estimate reflector depth from forward-modeled migration responses.

    Each row of `point_spread` must be the image of a unit perturbation at
    the corresponding candidate depth. Use the same station selection,
    preprocessing, shaping wavelet, aperture, residual beams, velocity
    model and migration grid for these responses and `observed`.
    A response may represent a local patch of an interface instead of a
    voxel impulse. Flatten spatial and frequency dimensions in the same
    order, or pass arrays with those dimensions intact.

    At each depth this function fits a real signed amplitude by weighted
    least squares. It selects the depth with maximum absolute weighted
    correlation, then interpolates the fit score locally between depth
    samples. Weights are relative inverse variances or a common mask
    (zero excludes a sample). They must be the same across all candidate
    depths. NaN values are allowed at excluded samples.

    The returned correlation retains polarity and measures template
    agreement. It is not a probability or an uncertainty estimate.
    Select a window around one reflector and use a calibrated
    perturbation geometry. Overlapping reflectors or an incorrect
    wavelet, aperture or velocity model can bias the result.
    """
    observed = np.asarray(observed, dtype=float)
    point_spread = np.asarray(point_spread, dtype=float)
    depths = np.asarray(depths, dtype=float)
    if (
        depths.ndim != 1
        or depths.size < 3
        or not np.isfinite(depths).all()
        or np.any(np.diff(depths) <= 0)
    ):
        raise ValueError("depths must contain at least three increasing finite values")
    if point_spread.shape != (depths.size, *observed.shape):
        raise ValueError("point_spread must contain one observed-shaped image per depth")
    if weights is None:
        weights = np.ones(observed.shape, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
        if (
            weights.shape != observed.shape
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
        ):
            raise ValueError("weights must match observed and be finite and nonnegative")
    used = weights.ravel() > 0
    if not np.any(used):
        raise ValueError("At least one sample must have positive weight")
    scale = np.sqrt(weights.ravel()[used])
    y = observed.ravel()[used] * scale
    responses = point_spread.reshape(depths.size, -1)[:, used] * scale
    if not np.isfinite(y).all() or not np.isfinite(responses).all():
        raise ValueError("Active samples must be finite in all images")
    data_norm = np.linalg.norm(y)
    response_norm = np.linalg.norm(responses, axis=1)
    if data_norm == 0 or np.any(response_norm == 0):
        raise ValueError("Observed image and candidate responses need nonzero support")
    correlation = responses @ (y / data_norm) / response_norm
    index = int(np.argmax(np.abs(correlation)))
    depth = depths[index]
    response = responses[index]
    if 0 < index < len(depths) - 1:
        section = slice(index - 1, index + 2)
        offsets = depths[section] - depth
        curvature, slope, _ = np.polyfit(offsets, correlation[section] ** 2, 2)
        if curvature < 0:
            peak = -slope / (2 * curvature)
            if offsets[0] <= peak <= offsets[-1]:
                other = index + (1 if peak > 0 else -1)
                fraction = peak / (depths[other] - depth)
                interpolated = (1 - fraction) * response + fraction * responses[other]
                # Refine only when the interpolated response actually improves the fit.
                norm = np.linalg.norm(interpolated)
                if norm and (
                    abs(interpolated @ y) / norm
                    >= abs(response @ y) / response_norm[index]
                ):
                    depth += peak
                    response = interpolated
    norm = np.linalg.norm(response)
    projection = response @ (y / data_norm) / norm
    return DepthPSFFit(
        depth=float(depth),
        amplitude=float(projection * data_norm / norm),
        correlation=float(np.clip(projection, -1, 1)),
    )
