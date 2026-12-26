"""Reduce physical RF loss gradients and solve matrix-free model updates."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


def _real(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be finite and real")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and real")
    return array


def horizontal_grid_map(east, north, event_in_geographic_en, *, taper=None):
    """Map common grid values to event samples with sparse bilinear interpolation.

    Supply increasing geographic axes and event sample locations expressed as
    geographic (east, north) pairs in the same length units. Rows follow the
    C-order of the sample grid, columns that of the common [north, east] grid.
    Out-of-domain rows are zero. An optional fixed sample taper multiplies
    rows. The transpose is the discrete adjoint, including the same taper.
    """
    east = _real(east, "east axis")
    north = _real(north, "north axis")
    for axis in (east, north):
        if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0):
            raise ValueError("horizontal axes must be strictly increasing 1-D grids")
    samples = _real(event_in_geographic_en, "event grid")
    if samples.ndim < 2 or samples.shape[-1] != 2:
        raise ValueError("event grid must contain geographic (east, north) pairs")
    sample_shape = samples.shape[:-1]
    x, y = samples.reshape(-1, 2).T
    if taper is None:
        scale = np.ones(x.size)
    else:
        taper = _real(taper, "event taper")
        if taper.shape != sample_shape or np.any((taper < 0) | (taper > 1)):
            raise ValueError(
                "event taper must match the sample shape and lie in [0, 1]"
            )
        scale = taper.ravel()

    rows = np.flatnonzero(
        (x >= east[0])
        & (x <= east[-1])
        & (y >= north[0])
        & (y <= north[-1])
        & (scale > 0)
    )
    x, y = x[rows], y[rows]
    i = np.minimum(np.searchsorted(east, x, side="right") - 1, east.size - 2)
    j = np.minimum(np.searchsorted(north, y, side="right") - 1, north.size - 2)
    a = (x - east[i]) / (east[i + 1] - east[i])
    b = (y - north[j]) / (north[j + 1] - north[j])
    lower = j * east.size + i
    columns = np.stack((lower, lower + 1, lower + east.size, lower + east.size + 1))
    weights = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b))
    interpolation = csr_matrix(
        ((weights * scale[rows]).ravel(), (np.tile(rows, 4), columns.ravel())),
        shape=(scale.size, east.size * north.size),
    )
    interpolation.eliminate_zeros()
    return interpolation


def _mask(value, shape):
    if value is None:
        return np.ones(shape, dtype=bool)
    result = np.asarray(value)
    if result.shape != shape or result.dtype != np.dtype(bool):
        raise ValueError("model masks must be Boolean with the exact field shape")
    return result.copy()


@dataclass(frozen=True)
class RFModelField:
    """Arrays in the common depth-in-m and log(rho, Vp, Vs) model coordinates."""

    depth: np.ndarray
    volume: np.ndarray


@dataclass(frozen=True)
class AdjointImageTerms:
    """Signed data RHS contributions, in inverse physical parameter units."""

    model_id: str
    observation_ids: frozenset[str]
    rhs: RFModelField
    depth_mask: np.ndarray
    volume_mask: np.ndarray

    def merge(self, other):
        """Reduce disjoint measurements with exactly the same model and masks."""
        if (
            self.model_id != other.model_id
            or not np.array_equal(self.depth_mask, other.depth_mask)
            or not np.array_equal(self.volume_mask, other.volume_mask)
        ):
            raise ValueError("adjoint blocks require a common model, grid and masks")
        if not self.observation_ids.isdisjoint(other.observation_ids):
            raise ValueError("duplicate observation block in adjoint reduction")
        depth = _real(self.rhs.depth + other.rhs.depth, "depth sum")
        volume = _real(self.rhs.volume + other.rhs.volume, "volume sum")
        return AdjointImageTerms(
            self.model_id,
            self.observation_ids | other.observation_ids,
            RFModelField(depth, volume),
            self.depth_mask,
            self.volume_mask,
        )


def adjoint_terms(
    depth_per_m,
    log_volume,
    *,
    model_id,
    observation_id,
    depth_mask=None,
    volume_mask=None,
):
    """Convert one DGRtm data-loss gradient to an observed-minus-modeled RHS.

    Supply derivatives of half the weighted squared RF residual norm.
    The depth field uses positive-down interface heights in meters. The
    volume field uses log density, log Vp and log Vs in its last axis.
    Pass a model ID that fixes the reference, geometry, physical units
    and parameter ordering. When resampling an event model, pull the
    gradient back with the transpose of the event's parameter mapping
    before accumulating. Use a unique ID for each disjoint observation
    block and apply a common active-model mask to all blocks.
    """
    if not all(isinstance(x, str) and x.strip() for x in (model_id, observation_id)):
        raise ValueError("nonempty model and observation IDs are required")
    depth = _real(depth_per_m, "depth gradient")
    volume = _real(log_volume, "volume gradient")
    if depth.ndim < 1 or not depth.size or volume.ndim < 2 or volume.shape[-1] != 3:
        raise ValueError(
            "expected interface heights and a 3-component log-volume field"
        )
    hm = _mask(depth_mask, depth.shape)
    vm = _mask(volume_mask, volume.shape)
    return AdjointImageTerms(
        model_id,
        frozenset((observation_id,)),
        RFModelField(
            np.negative(depth, out=np.zeros_like(depth), where=hm),
            np.negative(volume, out=np.zeros_like(volume), where=vm),
        ),
        hm,
        vm,
    )


def solve_adjoint_update(
    terms,
    data_normal,
    *,
    depth_scale,
    volume_scale,
    prior_precision=1.0,
    reference_offset=None,
    rtol=1e-5,
    maxiter=None,
):
    """Joint Gauss–Newton increment with a shared diagonal Gaussian prior.

    data_normal takes an RFModelField of physical increments and returns
    an RFModelField of data-only Hessian products in inverse physical units.
    Implement it with the common-model push-forward, the linearized elastic
    forward solve, the RF measurement derivative, observation precision
    and the corresponding adjoints. Sum its results over exactly the
    observations used for terms. Keep the linearization and weights fixed.

    Positive depth_scale and volume_scale (broadcastable to the fields)
    are physical units per dimensionless model unit. Solve in that scaled
    space and return a physical increment. prior_precision is a strictly
    positive scalar precision on dimensionless coordinates, applied once
    after reducing the events. reference_offset is an optional RFModelField
    of current model minus prior mean in physical units. Inactive coordinates
    are fixed. The callback must represent a symmetric positive semidefinite
    normal operator. The function reports failure if CG does not converge.
    An explicit maxiter also caps the number of data_normal evaluations.
    """
    hm, vm = terms.depth_mask, terms.volume_mask
    nh, nv = np.count_nonzero(hm), np.count_nonzero(vm)
    if nh + nv == 0:
        raise ValueError("at least one active model coordinate is required")

    def scales(values, mask):
        array = np.broadcast_to(_real(values, "scale"), mask.shape)[mask]
        if np.any(array <= 0):
            raise ValueError("active model scales must be positive")
        return array

    sh, sv = scales(depth_scale, hm), scales(volume_scale, vm)
    if not np.isfinite(prior_precision) or prior_precision <= 0:
        raise ValueError("prior_precision must be finite and positive")

    if not np.isfinite(rtol) or rtol <= 0:
        raise ValueError("rtol must be finite and positive")
    if maxiter is not None and (
        not isinstance(maxiter, (int, np.integer)) or maxiter <= 0
    ):
        raise ValueError("maxiter must be a positive integer")

    def pack(field, hs, vs):
        depth = _real(field.depth, "depth field")
        volume = _real(field.volume, "volume field")
        if depth.shape != hm.shape or volume.shape != vm.shape:
            raise ValueError("physical field must match the common model dimensions")
        return np.concatenate((depth[hm] * hs, volume[vm] * vs))

    def physical(vector):
        depth = np.zeros(hm.shape)
        volume = np.zeros(vm.shape)
        depth[hm] = sh * vector[:nh]
        volume[vm] = sv * vector[nh:]
        return RFModelField(depth, volume)

    rhs = pack(terms.rhs, sh, sv)
    if reference_offset is not None:
        rhs -= prior_precision * pack(reference_offset, 1 / sh, 1 / sv)

    evaluations = 0

    def matvec(vector):
        nonlocal evaluations
        if maxiter is not None and evaluations == maxiter:
            raise RuntimeError(
                f"matrix-free adjoint update did not converge (CG status {maxiter})"
            )
        evaluations += 1
        return pack(data_normal(physical(vector)), sh, sv) + prior_precision * vector

    normal = LinearOperator((len(rhs), len(rhs)), matvec=matvec, dtype=np.float64)
    # SciPy can check the residual only before an iteration. Allow the
    # final check without granting another expensive data_normal action.
    cg_limit = None if maxiter is None else int(maxiter) + 1
    delta, info = cg(normal, rhs, rtol=rtol, atol=0.0, maxiter=cg_limit)
    if info or not np.isfinite(delta).all():
        raise RuntimeError(
            f"matrix-free adjoint update did not converge (CG status {info})"
        )
    return physical(delta)
