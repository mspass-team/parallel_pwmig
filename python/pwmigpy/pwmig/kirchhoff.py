"""Paired station-domain Ps Kirchhoff modeling and migration on a 3-D tile.

The caller supplies one physical Ps lag and signed gain per observation and
voxel. SH and SV measurements can be treated as separate observations. The
wavelet's middle sample is at the conversion lag, and each trace can have
its own P-relative start time. The output has the same trace count and
sample count as the input clock.

Use `migrate_ps` to sum event batches on the same tile before dividing.
For a single batch with observation precisions, `op.aslinearoperator(precision)`
exposes the square-root weighted operator to SciPy least-squares solvers.
Supply data multiplied by the same square-root weights.
"""

from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from operator import add, index

import numpy as np
from scipy.fft import dctn, idctn
from scipy.signal import fftconvolve, hilbert
from scipy.sparse.linalg import LinearOperator, cg

_BLOCK_CELLS = 1 << 18


def _real(values, name, *, mask_fill=None):
    array = np.asanyarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numbers")
    if np.ma.isMaskedArray(array) and np.ma.is_masked(array):
        if mask_fill is None:
            raise ValueError(f"{name} must not contain masked values")
        array = array.astype(float).filled(mask_fill)
    return np.asarray(array)


def _wavelets(value, observations):
    def pulse(samples):
        wavelet = _real(samples, "wavelet")
        if wavelet.ndim != 1 or wavelet.size % 2 != 1 or not np.isfinite(wavelet).all():
            raise ValueError(
                "wavelet must have an odd number of finite samples per observation"
            )
        return np.array(wavelet, dtype=float, copy=True)

    try:
        array = np.asanyarray(value)
    except ValueError:  # Wavelet lengths may differ by observation.
        array = None
    if array is not None and array.ndim == 1:
        return (pulse(array),) * observations
    if (array is not None and array.ndim != 2) or len(value) != observations:
        raise ValueError("Expected one shared wavelet or one wavelet per observation")
    return tuple(pulse(samples) for samples in value)


@dataclass(frozen=True)
class _RayBlock:
    cells: slice | np.ndarray
    lower: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @property
    def upper(self):
        # Exact integer centers at the last sample need no upper deposition.
        return self.lower + (self.right != 0)


class FresnelBasis:
    """Self-adjoint horizontal Gaussian basis for a Cartesian Ps image.

    The paraxial one-way estimate of the first Fresnel radius is
    sqrt(z * Vs / f). The Gaussian standard deviation is a fraction of
    this radius, in km. Supply scalar or per-depth S speeds and an
    effective signal frequency independent of display shaping.
    Reflecting lateral edges preserve a constant image at every depth.
    This optional spatial prior leaves the vertical coordinates free.
    """

    def __init__(
        self,
        horizontal_shape,
        spacing_km,
        depth_km,
        vs_km_s,
        frequency_hz,
        *,
        fraction=0.5,
    ):
        nx, ny = map(index, horizontal_shape)
        depth = _real(depth_km, "depth_km")
        velocity = np.broadcast_to(_real(vs_km_s, "vs_km_s"), depth.shape)
        steps = np.broadcast_to(_real(spacing_km, "spacing_km"), (2,))
        if (
            min(nx, ny) < 1
            or depth.ndim != 1
            or not depth.size
            or not np.isfinite(depth).all()
            or np.any(depth < 0)
            or not np.isfinite(velocity).all()
            or np.any(velocity <= 0)
            or not np.isfinite(steps).all()
            or np.any(steps <= 0)
            or not np.isfinite(frequency_hz)
            or frequency_hz <= 0
            or not np.isfinite(fraction)
            or fraction <= 0
        ):
            raise ValueError("Invalid lateral grid, speed, depth, frequency or width")
        kx = np.pi * np.arange(nx) / (nx * steps[0])
        ky = np.pi * np.arange(ny) / (ny * steps[1])
        variance = fraction**2 * depth * velocity / frequency_hz
        k2 = kx[:, None] ** 2 + ky[None, :] ** 2
        self._filter = np.exp(-0.5 * k2[..., None] * variance)

    def __call__(self, model):
        model = _real(model, "model")
        if model.shape != self._filter.shape:
            raise ValueError("The image tile must match the Fresnel grid")
        spectrum = dctn(model, axes=(0, 1), norm="ortho")
        return idctn(spectrum * self._filter, axes=(0, 1), norm="ortho")


class PsKirchhoff:
    """Matrix-free, signed Kirchhoff operator with a matched discrete adjoint.

    `lag_s` and `gain` have shape (observation, i, j, k). A zero gain
    suppresses that ray and permits a NaN lag. A trace uses a positive shared
    sample interval `dt`, its start `t0` (scalar or one per observation),
    and a shared sample count `npts`. Use one shared odd-length wavelet or a
    sequence of wavelets indexed by observation. The midpoint is
    at zero lag. Rays whose shifted wavelet does not fully fit into the trace
    contribute neither amplitude nor illumination.

    The operator retains only supported geometry in bounded voxel blocks,
    with no arrays indexed by both voxels and wavelet taps.
    """

    def __init__(self, lag_s, gain, wavelet, dt, t0, npts):
        lags = _real(lag_s, "lag_s", mask_fill=np.nan)
        gains = _real(gain, "gain", mask_fill=0.0)
        if lags.ndim != 4 or not all(lags.shape) or gains.shape != lags.shape:
            raise ValueError(
                "lag_s and gain must have the same nonempty (observation, i, j, k) shape"
            )
        if isinstance(npts, (bool, np.bool_)):
            raise ValueError("npts must be a positive integer")
        try:
            self.npts = index(npts)
        except TypeError as exc:
            raise ValueError("npts must be a positive integer") from exc
        self.dt = float(dt)
        self.n_observations, *shape = lags.shape
        self.grid_shape = tuple(shape)
        self.n_voxels = int(np.prod(shape))
        if not np.isfinite(self.dt) or self.dt <= 0 or self.npts <= 0:
            raise ValueError("dt and npts must be finite and positive")
        starts = _real(t0, "t0")
        if (
            starts.shape not in ((), (self.n_observations,))
            or not np.isfinite(starts).all()
        ):
            raise ValueError(
                "t0 must be one finite start or one finite start per observation"
            )
        self.t0 = np.broadcast_to(starts, (self.n_observations,)).astype(
            float, copy=True
        )
        self._wavelets = _wavelets(wavelet, self.n_observations)
        self._rows = tuple(
            tuple(
                self._ray_blocks(lags[i], gains[i], start, len(self._wavelets[i]) // 2)
            )
            for i, start in enumerate(self.t0)
        )

    def with_wavelet(self, wavelet):
        """Use new pulses on the same ray geometry and trace clocks.

        The sample count of each observation's wavelet must stay the same
        because that count determines the operator's supported rays.
        """
        pulses = _wavelets(wavelet, self.n_observations)
        if any(len(a) != len(b) for a, b in zip(pulses, self._wavelets, strict=True)):
            raise ValueError(
                "Replacement wavelets must preserve each observation's support"
            )
        result = copy(self)
        result._wavelets = pulses
        return result

    def _ray_blocks(self, lags, gains, start, radius):
        cell_dtype = np.int32 if self.n_voxels <= np.iinfo(np.int32).max else np.intp
        sample_dtype = np.int32 if self.npts <= np.iinfo(np.int32).max else np.intp
        last = self.npts - 1 - radius
        eps = np.finfo(float).eps
        for offset in range(0, self.n_voxels, _BLOCK_CELLS):
            limit = min(offset + _BLOCK_CELLS, self.n_voxels)
            gain = np.asarray(gains.flat[offset:limit], dtype=float)
            lag = np.asarray(lags.flat[offset:limit], dtype=float)
            if not np.isfinite(gain).all() or np.isinf(lag).any():
                raise ValueError(
                    "Gains must be finite and lags must be finite or masked by zero gain"
                )
            active = np.flatnonzero(gain)
            if not len(active):
                continue
            lag = lag[active]
            if not np.isfinite(lag).all():
                raise ValueError("A nonzero gain requires a finite conversion lag")
            # Snap only within the arithmetic uncertainty of the input clock.
            # This includes endpoints specified as t0 + integer * dt.
            with np.errstate(over="ignore"):
                coordinate = (lag - start) / self.dt
            nearby = (coordinate >= radius - 1) & (coordinate <= last + 1)
            if not np.any(nearby):
                continue
            active, lag, coordinate = active[nearby], lag[nearby], coordinate[nearby]
            nearest = np.rint(coordinate)
            tolerance = (
                4
                * eps
                * np.maximum(np.maximum(np.abs(lag), abs(start)), self.dt)
                / self.dt
            )
            coordinate = np.where(
                np.abs(coordinate - nearest) <= tolerance, nearest, coordinate
            )
            valid = (coordinate >= radius) & (coordinate <= last)
            if not np.any(valid):
                continue
            active, coordinate = active[valid], coordinate[valid]
            lower = coordinate.astype(sample_dtype)
            fraction = coordinate - lower
            ray_gain = gain[active]
            cells = (
                slice(offset, limit)
                if len(active) == limit - offset
                else (active + offset).astype(cell_dtype)
            )
            yield _RayBlock(
                cells, lower, ray_gain * (1.0 - fraction), ray_gain * fraction
            )

    def _convolve(self, trace, wavelet):
        radius = len(wavelet) // 2
        return np.convolve(trace, wavelet)[radius : radius + self.npts]

    def _precision(self, precision):
        if precision is None:
            return np.ones(self.n_observations)
        weights = _real(precision, "precision")
        if (
            weights.shape not in ((), (self.n_observations,))
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
        ):
            raise ValueError(
                "Precision must be finite and nonnegative with one value per observation"
            )
        return np.broadcast_to(weights, (self.n_observations,)).astype(
            float, copy=False
        )

    def forward(self, model):
        """Deposit a real grid perturbation and convolve with the signed wavelet."""
        model = _real(model, "model")
        if model.shape != self.grid_shape or not np.isfinite(model).all():
            raise ValueError("Expected a finite model on the operator grid")
        model = model.ravel()
        traces = np.zeros((self.n_observations, self.npts))
        for i, blocks in enumerate(self._rows):
            if not blocks:
                continue
            trace = traces[i]
            for rays in blocks:
                cell_values = model[rays.cells]
                trace += np.bincount(
                    rays.lower, cell_values * rays.left, minlength=self.npts
                )
                trace += np.bincount(
                    rays.upper, cell_values * rays.right, minlength=self.npts
                )
            trace[:] = self._convolve(trace, self._wavelets[i])
        return traces

    def _stack(self, data, precision):
        data = _real(data, "data")
        if data.shape != (self.n_observations, self.npts):
            raise ValueError("Expected waveform data with shape (observation, sample)")
        result = np.zeros(self.n_voxels)
        for i, (blocks, weight) in enumerate(zip(self._rows, precision, strict=True)):
            if weight == 0:
                continue
            if not np.isfinite(data[i]).all():
                raise ValueError(
                    "Data must be finite on observations with positive precision"
                )
            if not blocks:
                continue
            correlation = self._convolve(data[i], self._wavelets[i][::-1])
            for rays in blocks:
                result[rays.cells] += weight * (
                    rays.left * correlation[rays.lower]
                    + rays.right * correlation[rays.upper]
                )
        return result.reshape(self.grid_shape)

    def adjoint(self, data):
        """Apply the exact transpose of fractional deposition and convolution."""
        return self._stack(data, self._precision(None))

    def illumination(self, precision=None):
        """Return the exact diagonal of the precision-weighted normal operator."""
        result = np.zeros(self.n_voxels)
        for i, (blocks, weight) in enumerate(
            zip(self._rows, self._precision(precision), strict=True)
        ):
            if not blocks or weight == 0:
                continue
            pulse = self._wavelets[i]
            energy = pulse @ pulse
            # This equals 2 * (wavelet energy + adjacent-tap cross term),
            # written as squares for nearly cancelling high-frequency pulses.
            pair = pulse[:-1] + pulse[1:]
            interaction = pair @ pair + pulse[0] ** 2 + pulse[-1] ** 2
            for rays in blocks:
                result[rays.cells] += weight * (
                    (rays.left - rays.right) ** 2 * energy
                    + rays.left * rays.right * interaction
                )
        return result.reshape(self.grid_shape)

    def migrate(self, data, precision=None):
        """Return weighted gradient and illumination to sum before normalization."""
        weights = self._precision(precision)
        return self._stack(data, weights), self.illumination(weights)

    def normal(self, model, precision=None):
        """Apply the precision-weighted normal operator to a grid."""
        return self._stack(self.forward(model), self._precision(precision))

    def aslinearoperator(self, precision=None):
        """Return a SciPy operator with square-root observation precision scaling."""
        scale = np.sqrt(self._precision(precision))[:, None]

        def matvec(vector):
            return (scale * self.forward(vector.reshape(self.grid_shape))).ravel()

        def rmatvec(vector):
            return self._stack(
                vector.reshape(self.n_observations, self.npts), scale[:, 0]
            ).ravel()

        return LinearOperator(
            (self.n_observations * self.npts, self.n_voxels),
            matvec=matvec,
            rmatvec=rmatvec,
            dtype=float,
        )

    @classmethod
    def from_ensemble(
        cls,
        ensemble,
        lag_s,
        wavelet,
        *,
        component=1,
        gain=None,
        observation_ids=None,
        id_key="sta",
    ):
        """Build an operator and a data matrix from MsPASS receiver functions.

        Select a signed component of a 3C ensemble by its integer row, or
        pass `component=None` for scalar traces. Traces must be live on a
        relative clock with the same sample interval and count. Distinct
        starts are retained. When `observation_ids` is supplied, its values
        must match the trace metadata in `id_key` in the same order as the
        geometry. Without IDs the caller is responsible for using ensemble
        order. Gains default to 1, or can be uniform, per observation, or
        specified per observation and voxel.
        """
        from mspasspy.ccore.seismic import TimeReferenceType

        lags = _real(lag_s, "lag_s", mask_fill=np.nan)
        members = ensemble.member
        if (
            not ensemble.live
            or not len(members)
            or lags.ndim != 4
            or len(members) != len(lags)
        ):
            raise ValueError(
                "Expected one geometry row per trace in a live MsPASS ensemble"
            )
        if observation_ids is not None:
            ids = tuple(observation_ids)
            if len(members) != len(ids) or any(
                not trace.is_defined(id_key) or trace[id_key] != label
                for trace, label in zip(members, ids, strict=True)
            ):
                raise ValueError(
                    "Trace observations do not match the geometry IDs and order"
                )
        if component is not None:
            if (
                isinstance(component, (bool, np.bool_))
                or not isinstance(component, (int, np.integer))
                or not 0 <= component < 3
            ):
                raise ValueError(
                    "component must be 0, 1, or 2 for a three-component trace"
                )
        dt, count = members[0].dt, members[0].npts
        starts = np.empty(len(members))
        values = np.empty((len(members), count))
        for i, trace in enumerate(members):
            if not trace.live or trace.tref != TimeReferenceType.Relative:
                raise ValueError(
                    "Kirchhoff input traces must be live with P-relative sample clocks"
                )
            if trace.dt != dt or trace.npts != count or not np.isfinite(trace.t0):
                raise ValueError(
                    "Kirchhoff traces must share dt and npts with finite start times"
                )
            if trace.is_defined("pwstack_support"):
                raise ValueError("Kirchhoff traces must have complete sample support")
            starts[i] = trace.t0
            samples = _real(trace.data, "RF trace data")
            expected = (count,) if component is None else (3, count)
            if samples.shape != expected:
                raise ValueError("Invalid RF waveform shape for the selected component")
            trace_data = samples if component is None else samples[component]
            if not np.isfinite(trace_data).all():
                raise ValueError("Selected RF component contains nonfinite samples")
            values[i] = trace_data
        gains = _real(1.0 if gain is None else gain, "gain", mask_fill=0.0)
        if gains.shape == (len(members),):
            gains = gains[:, None, None, None]
        gains = np.broadcast_to(gains, lags.shape)
        return cls(lags, gains, wavelet, dt, starts, count), values


def _migration_batch(batch, quadrature=False):
    operator, data, precision = batch
    if not isinstance(operator, PsKirchhoff):
        raise ValueError(
            "Each batch must contain a PsKirchhoff operator, data, and precision"
        )
    weights = operator._precision(precision)
    gradient, illumination = operator.migrate(data, weights)
    if quadrature:
        traces = np.where(weights[:, None] > 0, _real(data, "data"), 0.0)
        analytic = hilbert(traces, N=2 * operator.npts, axis=-1)
        gradient = gradient.astype(complex)
        gradient.imag = operator._stack(analytic.imag[:, : operator.npts], weights)
    return operator, weights, gradient, illumination


def _gradient_pair(batch):
    return batch[2:]


def _normal_state(batch):
    return batch[:2]


def _sum_gradient_pairs(first, second):
    if first[0].shape != second[0].shape:
        raise ValueError("All Kirchhoff batches must refer to the same tile")
    return first[0] + second[0], first[1] + second[1]


def _normal_action(batch, model):
    return batch[0].normal(model, batch[1])


def _dask_tile_sum(client, futures, combine, owned):
    """Reduce on workers and retrieve one tile at the driver."""
    while len(futures) > 1:
        level = []
        for i in range(0, len(futures) - 1, 2):
            merged = client.submit(combine, futures[i], futures[i + 1], pure=False)
            owned.callback(merged.release)
            level.append(merged)
        if len(futures) % 2:
            level.append(futures[-1])
        futures = level
    return futures[0].result()


def _image_result(gradient, illumination, iterations, damping, basis, normal):
    if not np.isfinite(gradient).all() or not np.isfinite(illumination).all():
        raise ValueError("Joint Kirchhoff gradient and illumination must be finite")
    positive = illumination > 0
    root = np.sqrt(illumination)
    result = {
        "gradient": gradient,
        "illumination": illumination,
        "score": np.divide(gradient, root, where=positive, out=np.zeros_like(gradient)),
        "normalized": np.divide(
            gradient, illumination, where=positive, out=np.zeros_like(gradient)
        ),
    }

    def apply_basis(tile):
        if basis is None:
            return tile
        source = tile.view()
        source.setflags(write=False)
        filtered = _real(basis(source), "basis output")
        if filtered.shape != gradient.shape or not np.isfinite(filtered).all():
            raise ValueError(
                "The basis must return a finite real grid on the input tile"
            )
        return filtered

    if basis is not None:
        result["projected"] = apply_basis(gradient)
    if not iterations:
        return result

    def matvec(vector):
        tile = vector.reshape(gradient.shape)
        action = apply_basis(normal(apply_basis(tile)))
        return (action + damping * tile).ravel()

    size = gradient.size
    system = LinearOperator((size, size), matvec=matvec, dtype=float)
    rhs = result.get("projected", gradient).ravel()
    coefficients, info = cg(system, rhs, maxiter=iterations, atol=0.0, rtol=1e-14)
    if info < 0 or not np.isfinite(coefficients).all():
        raise RuntimeError(
            "Kirchhoff conjugate gradients did not return finite coefficients"
        )
    result["image"] = apply_basis(coefficients.reshape(gradient.shape))
    return result


def migrate_ps(
    batches, *, iterations=0, damping=0.0, client=None, basis=None, quadrature=False
):
    """Jointly migrate observation batches/events on one common image tile.

    Each batch contains `(PsKirchhoff, data, precision)`. Operators must
    describe the same tile in the same coordinates and voxel order.
    Return the summed native gradient and exact illumination, together
    with gradient divided by the square root of illumination (`score`)
    and by illumination (`normalized`). Both ratios are zero wherever
    illumination is zero.

    Supplying a basis also returns its adjoint action on the gradient
    in `projected`. The unfiltered illumination continues to refer to the
    original voxel basis. With `quadrature=True`, also return the raw adjoint
    of the Hilbert-transformed RF traces, using the same precision. The
    traces are zero padded to twice their original sample count and cropped
    to the original clock after transformation.

    With positive `iterations`, run conjugate gradients for at most that
    many steps and return `image`. The optional `basis` must be a
    deterministic, self-adjoint linear map from the read-only input grid
    to a grid of the same shape. Use it, for example, for a symmetric
    horizontal low-pass. The solver uses the normal action on the mapped
    coefficients and adds `damping` times the coefficient identity.
    Damping is specified in absolute normal-operator units, independent
    of event count or illumination. The returned image is the mapped
    solution. Neither basis nor damping enters the gradient or illumination.

    A synchronous Dask client keeps the per-batch operators and weights
    on workers. Inputs may be concrete batches or futures for batches.
    Only gradients, illumination, trial models, and normal actions enter
    the tile reduction. Without a client, supply concrete Python batches.
    """
    try:
        iterations = index(iterations)
    except TypeError as exc:
        raise ValueError("iterations must be a nonnegative integer") from exc
    damping = float(damping)
    if iterations < 0 or not np.isfinite(damping) or damping < 0:
        raise ValueError("iterations and damping must be finite and nonnegative")
    if basis is not None and not callable(basis):
        raise ValueError("basis must be a self-adjoint callable")

    def finish(total, normal):
        gradient, illumination = total
        if quadrature and not np.isfinite(gradient.imag).all():
            raise ValueError("Joint Kirchhoff quadrature must be finite")
        real_gradient = gradient.real.copy() if quadrature else gradient
        result = _image_result(
            real_gradient, illumination, iterations, damping, basis, normal
        )
        if quadrature:
            result["quadrature"] = gradient.imag.copy()
        return result

    if client is None:
        operators = []
        total = None
        for batch in batches:
            operator, weights, gradient, illumination = _migration_batch(
                batch, quadrature
            )
            if total is None:
                total = gradient, illumination
            else:
                if total[0].shape != gradient.shape:
                    raise ValueError(
                        "All Kirchhoff batches must refer to the same tile"
                    )
                total[0][:] += gradient
                total[1][:] += illumination
            if iterations:
                operators.append((operator, weights))
        if total is None:
            raise ValueError("At least one Kirchhoff batch is required")

        def normal(model):
            result = np.zeros_like(model, dtype=float)
            for operator, weights in operators:
                result += operator.normal(model, weights)
            return result

        return finish(total, normal)

    with ExitStack() as resident:
        states = []
        with ExitStack() as owned:
            parts = []
            for batch in batches:
                prepared = client.submit(
                    _migration_batch, batch, quadrature, pure=False
                )
                owned.callback(prepared.release)
                contribution = client.submit(_gradient_pair, prepared, pure=False)
                owned.callback(contribution.release)
                parts.append(contribution)
                if iterations:
                    state = client.submit(_normal_state, prepared, pure=False)
                    resident.callback(state.release)
                    states.append(state)
            if not parts:
                raise ValueError("At least one Kirchhoff batch is required")
            total = _dask_tile_sum(client, parts, _sum_gradient_pairs, owned)

        def normal(model):
            with ExitStack() as owned:
                trial = client.scatter([np.ascontiguousarray(model)], hash=False)[0]
                owned.callback(trial.release)
                actions = []
                for state in states:
                    action = client.submit(_normal_action, state, trial, pure=False)
                    owned.callback(action.release)
                    actions.append(action)
                return _dask_tile_sum(client, actions, add, owned)

        return finish(total, normal)


def _plane_system(batch):
    operator, data, precision = batch
    if not isinstance(operator, PsKirchhoff):
        raise ValueError(
            "Each batch must contain a PsKirchhoff operator, data, and precision"
        )
    data = _real(data, "data")
    if data.shape != (operator.n_observations, operator.npts):
        raise ValueError("Expected waveform data with shape (observation, sample)")
    weights = operator._precision(precision)
    nz = operator.grid_shape[-1]
    gram, rhs = np.zeros((nz, nz)), np.zeros(nz)
    design = np.empty((nz, operator.npts))
    for i in np.flatnonzero(weights):
        trace = data[i]
        if not np.isfinite(trace).all():
            raise ValueError(
                "Data must be finite on observations with positive precision"
            )
        if not operator._rows[i]:
            continue
        design.fill(0.0)
        for rays in operator._rows[i]:
            cells = rays.cells
            if isinstance(cells, slice):
                cells = np.arange(cells.start, cells.stop)
            offsets = (cells % nz).astype(np.intp, copy=False) * operator.npts
            for samples, values in ((rays.lower, rays.left), (rays.upper, rays.right)):
                design.ravel()[:] += np.bincount(
                    offsets + samples, weights=values, minlength=design.size
                )
        # Convolve all depth responses along time only. Unsupported rays
        # were already removed when the operator was built.
        response = fftconvolve(
            design, operator._wavelets[i][None, :], mode="same", axes=1
        )
        gram += weights[i] * (response @ response.T)
        rhs += weights[i] * (response @ trace)
    return operator.grid_shape, gram, rhs


def _sum_plane_systems(first, second):
    shape, gram, rhs = first
    if shape != second[0]:
        raise ValueError("All Kirchhoff batches must refer to the same tile")
    return shape, gram + second[1], rhs + second[2]


def fit_ps_plane(batches, *, rcond=0.01, client=None):
    """Fit one horizontally constant signed amplitude per depth.

    Batches contain `(PsKirchhoff, data, precision)` on one common 3-D tile.
    The fit uses each observation's modeling wavelet and ignores zero
    precision observations. Return the depth `profile` and retained `rank`.
    Retain singular values above `rcond` times the largest, subject to the
    precision of the Gram eigenvalues.

    A synchronous Dask client accepts concrete batches or batch futures.
    Only the additive depth Gram matrices and right-hand sides are reduced.
    """
    rcond = float(rcond)
    if not np.isfinite(rcond) or rcond < 0:
        raise ValueError("rcond must be finite and nonnegative")

    if client is None:
        total = None
        for batch in batches:
            system = _plane_system(batch)
            total = system if total is None else _sum_plane_systems(total, system)
        if total is None:
            raise ValueError("At least one Kirchhoff batch is required")
    else:
        with ExitStack() as owned:
            futures = []
            for batch in batches:
                future = client.submit(_plane_system, batch, pure=False)
                owned.callback(future.release)
                futures.append(future)
            if not futures:
                raise ValueError("At least one Kirchhoff batch is required")
            total = _dask_tile_sum(client, futures, _sum_plane_systems, owned)

    _, gram, rhs = total
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        raise ValueError("The joint plane system must be finite")
    eigenvalues, vectors = np.linalg.eigh(gram)
    eps = np.finfo(float).eps
    cutoff = max(min(rcond, 1.0) ** 2, eps * len(rhs))
    keep = eigenvalues > cutoff * max(eigenvalues[-1], 0.0)
    retained = vectors[:, keep]
    profile = retained @ ((retained.T @ rhs) / eigenvalues[keep])
    if not np.isfinite(profile).all():
        raise ValueError("The joint plane profile must be finite")
    return {"profile": profile, "rank": int(keep.sum())}


def _weighted_unit_phasor(real, imag, weight):
    # Scaling first keeps the norm finite even for values near the float limits.
    real, imag = np.asarray(real, dtype=float), np.asarray(imag, dtype=float)
    scale = np.maximum(np.abs(real), np.abs(imag))
    nonzero = scale > 0
    unit = np.zeros(real.shape, dtype=complex)
    np.divide(real, scale, where=nonzero, out=unit.real)
    np.divide(imag, scale, where=nonzero, out=unit.imag)
    norm = np.hypot(unit.real, unit.imag)
    return unit * np.divide(weight, norm, where=nonzero, out=scale)


def stack_ps_sectors(sectors, basis):
    """Stack projected Ps gradients with local projected illumination.

    Stream one `migrate_ps` result per sector in a common 3-D tile. The
    same lateral basis projects the gradient and illumination separately.
    A sector contributes where projected illumination exceeds 1e-12 of
    that sector's maximum. Projected support may extend laterally beyond
    the original illuminated cells.

    Return the sum of projected gradients divided by their square-root
    illumination, normalized by the sum of those square roots. This is
    a local illumination approximation. The weight and usable sector
    count are zero where no sector contributes.

    When every sector includes quadrature, also return the signed `score`
    normalized by the square root of the sector count, the coherence of
    unit phasors weighted by square-root illumination, and their product
    (`phase_weighted`). `effective_sectors` measures the concentration of
    the same weights. These fields are zero outside usable support.
    """
    if not callable(basis):
        raise ValueError("basis must be callable")
    shape = None
    for sector in sectors:
        gradient = _real(sector["gradient"], "sector gradient")
        illumination = _real(sector["illumination"], "sector illumination")
        has_quadrature = "quadrature" in sector
        if shape is None:
            shape = gradient.shape
            numerator = np.zeros(shape)
            weight = np.zeros(shape)
            count = np.zeros(shape, dtype=np.int64)
            phase = np.zeros(shape, dtype=complex) if has_quadrature else None
            if has_quadrature:
                weight_norm = np.zeros(shape)
        if has_quadrature != (phase is not None):
            raise ValueError("Every sector must supply quadrature when any sector does")
        if (
            len(shape) != 3
            or not all(shape)
            or gradient.shape != shape
            or illumination.shape != shape
        ):
            raise ValueError("All sectors must have the same nonempty 3-D grid")
        if (
            not np.isfinite(gradient).all()
            or not np.isfinite(illumination).all()
            or np.any(illumination < 0)
        ):
            raise ValueError(
                "Sector gradients and nonnegative illumination must be finite"
            )
        if has_quadrature:
            quadrature = _real(sector["quadrature"], "sector quadrature")
            if quadrature.shape != shape or not np.isfinite(quadrature).all():
                raise ValueError("Sector quadrature must be finite on the input grid")
        if not np.any(illumination):
            continue
        projected_gradient = _real(basis(gradient), "projected sector gradient")
        projected_illumination = _real(
            basis(illumination), "projected sector illumination"
        )
        if projected_gradient.shape != shape or projected_illumination.shape != shape:
            raise ValueError("The basis must preserve the sector grid")
        if (
            not np.isfinite(projected_gradient).all()
            or not np.isfinite(projected_illumination).all()
        ):
            raise ValueError(
                "Projected sector gradients and illumination must be finite"
            )

        maximum = projected_illumination.max()
        usable = (projected_illumination > 0) & (
            projected_illumination > 1e-12 * maximum
        )
        root = np.sqrt(projected_illumination, where=usable, out=np.zeros(shape))
        numerator += np.divide(
            projected_gradient, root, where=usable, out=np.zeros(shape)
        )
        weight += root
        count += usable
        if has_quadrature:
            projected_quadrature = _real(
                basis(quadrature), "projected sector quadrature"
            )
            if (
                projected_quadrature.shape != shape
                or not np.isfinite(projected_quadrature).all()
            ):
                raise ValueError(
                    "Projected sector quadrature must be finite on the grid"
                )

            phase[usable] += _weighted_unit_phasor(
                projected_gradient[usable], projected_quadrature[usable], root[usable]
            )
            np.hypot(weight_norm, root, out=weight_norm)
    if shape is None:
        raise ValueError("At least one sector is required")
    if not np.isfinite(numerator).all() or not np.isfinite(weight).all():
        raise ValueError("Stacked gradients and weights must be finite")
    image = np.divide(numerator, weight, where=weight > 0, out=np.zeros(shape))
    if not np.isfinite(image).all():
        raise ValueError("The stacked sector image must be finite")
    result = {"image": image, "weight": weight, "sector_count": count}
    if phase is not None:
        supported = count > 0
        score = np.divide(
            numerator, np.sqrt(count), where=supported, out=np.zeros(shape)
        )
        np.divide(phase.real, weight, where=supported, out=phase.real)
        np.divide(phase.imag, weight, where=supported, out=phase.imag)
        coherence = np.clip(np.abs(phase), 0.0, 1.0)
        coherence[(count == 1) & (coherence > 0)] = 1.0
        effective = np.divide(weight, weight_norm, where=supported, out=np.zeros(shape))
        result.update(
            score=score,
            phase_coherence=coherence,
            phase_weighted=score * coherence,
            effective_sectors=effective**2,
        )
    return result


def separate_ps_plane(observed, predicted):
    """Separate paired sector images before clipping or map interpolation.

    Pass two outputs of stack_ps_sectors with the same rays, basis, sectors,
    wavelet and precisions. The second migrates the fitted horizontal model
    through the finite aperture. The returned "scattered" image is the
    signed residual. "balanced" restores just the laterally constant part
    of the prediction, in the least-squares metric of the stack numerator.
    Neither output changes the input images or selects a boundary depth.
    """
    weight = _real(observed["weight"], "weight")
    data = _real(observed["image"], "image")
    plane = _real(predicted["image"], "predicted image")
    if (
        data.ndim != 3
        or not all(data.shape)
        or weight.shape != data.shape
        or plane.shape != data.shape
        or not np.array_equal(weight, predicted["weight"])
        or not np.array_equal(observed["sector_count"], predicted["sector_count"])
        or not np.isfinite(data).all()
        or not np.isfinite(plane).all()
        or not np.isfinite(weight).all()
        or np.any(weight < 0)
    ):
        raise ValueError(
            "Expected paired finite sector images with identical support and weights"
        )
    scale = weight.max(axis=(0, 1))
    relative = np.divide(weight, scale, where=scale > 0, out=np.zeros(data.shape))
    power = relative**2
    total = power.sum(axis=(0, 1))
    power = np.divide(power, total, where=total > 0, out=power)
    regional = (power * plane).sum(axis=(0, 1))
    scattered = np.where(weight > 0, data - plane, 0.0)
    return {
        "scattered": scattered,
        "regional": regional,
        "balanced": np.where(weight > 0, scattered + regional, 0.0),
    }
