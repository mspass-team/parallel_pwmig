"""Signed, frequency-resolved whole-event PWMIG attributes."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ._diagnostics import _validate_migration_component
from ._stack_mode import weighting_mode


@dataclass(frozen=True)
class FrequencyImages:
    """Arrays on the caller's common migration grid.

    Image arrays are shaped (band, *grid). Coverage and event counts use
    *grid for shared coverage or (band, *grid) for per-band coverage.
    Undefined image values are NaN.
    """

    signed: np.ndarray
    event_power: np.ndarray
    coherence: np.ndarray
    coverage: np.ndarray
    event_count: np.ndarray
    effective_event_count: np.ndarray
    quadrature: np.ndarray | None


def _ratio(numerator, denominator):
    shape = np.broadcast_shapes(numerator.shape, denominator.shape)
    return np.divide(
        numerator,
        denominator,
        out=np.full(shape, np.nan),
        where=denominator > 0,
    )


def _real(values, label):
    y = np.asarray(values)
    if y.dtype.kind not in "fiu" or not np.isfinite(y).all():
        raise ValueError(f"{label} must be finite and real")
    return np.asarray(y, dtype=np.float64)


@dataclass(frozen=True)
class FrequencyStack:
    """Mergeable sufficient statistics for complete, disjoint event images.

    Call :meth:`from_event` with signed native migrated numerators and
    a common or band-resolved solid-angle grid. Call :meth:`merge`
    on workers and :meth:`images` after reducing. Treat arrays as read-only.
    Event IDs prevent accidental duplication after task retries. The
    caller's grid_id names the precise common coordinate and depth grid.
    """

    bands: tuple
    grid_id: str
    event_ids: frozenset
    numerator: np.ndarray
    second_moment: np.ndarray
    weight: np.ndarray
    weight_squared: np.ndarray
    event_count: np.ndarray
    quadrature: np.ndarray | None = None

    @classmethod
    def from_event(
        cls, bands, numerator, weight, *, event_id, grid_id, quadrature=None
    ):
        """Accumulate one complete event after all station/beam migration.

        `numerator` is the native **signed** image before solid-angle
        normalization, shaped (band, *grid). `weight` is a solid-angle
        array with shape *grid (shared) or (band, *grid) (per band).
        Use zero weight and numerator for unsupported cells.
        Optional `quadrature` is the migrated Hilbert component with the
        same coverage, supplied in the same band order.
        """
        if isinstance(bands, str):
            raise ValueError("bands must name individual frequency arms")
        bands = tuple(bands)
        if (
            not bands
            or any(not isinstance(b, str) or not b.strip() for b in bands)
            or len(set(bands)) != len(bands)
        ):
            raise ValueError("bands must have unique nonempty labels")
        if event_id is None or not str(event_id).strip():
            raise ValueError("event_id must identify one complete event")
        if not isinstance(grid_id, str) or not grid_id.strip():
            raise ValueError("grid_id must identify the common coordinate grid")

        signed = _real(numerator, "signed numerator")
        w = _real(weight, "coverage")
        if (
            signed.ndim < 2
            or signed.shape[0] != len(bands)
            or not w.size
            or w.shape not in (signed.shape, signed.shape[1:])
        ):
            raise ValueError("image and coverage shapes differ")
        if np.any(w < 0):
            raise ValueError("coverage must be nonnegative")
        usable = w > 0
        unsupported = np.broadcast_to(~usable, signed.shape)
        if np.any(signed[unsupported]):
            raise ValueError("unsupported cells must have zero numerator")
        imag = None if quadrature is None else _real(quadrature, "quadrature numerator")
        if imag is not None and (
            imag.shape != signed.shape or np.any(imag[unsupported])
        ):
            raise ValueError("quadrature must use the signed image grid and support")

        # Sum w |a|² over complete event images a=n/w. A coherent aperture
        # has already combined its stations, so this is event image power.
        power = np.divide(signed**2, w, where=usable, out=np.zeros_like(signed))
        if imag is not None:
            power += np.divide(imag**2, w, where=usable, out=np.zeros_like(imag))
        w2 = w**2
        if not np.isfinite(power).all() or not np.isfinite(w2).all():
            raise ValueError("event moment or coverage exceeds floating-point range")
        return cls(
            bands,
            grid_id,
            frozenset((str(event_id),)),
            signed.copy(),
            power,
            w.copy(),
            w2,
            usable.astype(np.int64),
            None if imag is None else imag.copy(),
        )

    def merge(self, other):
        """Return new statistics for both sets of events."""
        if (
            self.bands != other.bands
            or self.grid_id != other.grid_id
            or self.weight.shape != other.weight.shape
            or (self.quadrature is None) != (other.quadrature is None)
        ):
            raise ValueError("incompatible bands, grid or quadrature")
        if not self.event_ids.isdisjoint(other.event_ids):
            raise ValueError("duplicate event in frequency reduction")
        imag = None if self.quadrature is None else self.quadrature + other.quadrature
        return FrequencyStack(
            self.bands,
            self.grid_id,
            self.event_ids | other.event_ids,
            self.numerator + other.numerator,
            self.second_moment + other.second_moment,
            self.weight + other.weight,
            self.weight_squared + other.weight_squared,
            self.event_count + other.event_count,
            imag,
        )

    def images(self):
        """Return signed mean, event-image power, and inter-event coherence.

        Coherence is the coherent mean power divided by the mean event
        power. It is a signed-amplitude agreement statistic for real data,
        or a complex agreement statistic when quadrature was supplied.
        One nonzero event alone has coherence one. Inspect the event counts.
        """
        signed = _ratio(self.numerator, self.weight)
        power = _ratio(self.second_moment, self.weight)
        coherent_power = signed**2
        imag = None
        if self.quadrature is not None:
            imag = _ratio(self.quadrature, self.weight)
            coherent_power += imag**2
        return FrequencyImages(
            signed,
            power,
            np.clip(_ratio(coherent_power, power), 0.0, 1.0),
            self.weight.copy(),
            self.event_count.copy(),
            _ratio(self.weight**2, self.weight_squared),
            imag,
        )


def select_supported_band(ensemble, band, *, bandpass=True):
    """Copy live, supported MsPASS RFs from one native pseudostation gather.

    The requested (low_hz, high_hz) interval must fit inside each record's
    measured `RF_effective_band` from the direct-P signal/noise spectrum.
    Missing, failed, fixed or invalid evidence excludes that record. The optional zero-phase
    bandpass is enabled by default. Disable it for RFs already shaped to
    the requested band. An empty selection returns a dead ensemble.
    """
    from mspasspy.ccore.seismic import Seismogram, SeismogramEnsemble
    from mspasspy.ccore.utility import Metadata

    if not isinstance(ensemble, SeismogramEnsemble):
        raise TypeError("ensemble must be a MsPASS SeismogramEnsemble")
    edges = _real(band, "requested band")
    if edges.shape != (2,) or not 0 < edges[0] < edges[1]:
        raise ValueError("band must contain positive ascending endpoints in Hz")
    low, high = edges
    result = SeismogramEnsemble(Metadata(ensemble), len(ensemble.member))
    if ensemble.dead():
        return result
    if bandpass:
        from mspasspy.algorithms.signals import filter as mspass_filter

    for member in ensemble.member:
        if member.dead() or not member.is_defined("RF_effective_band"):
            continue
        evidence = member["RF_effective_band"]
        if (
            not isinstance(evidence, dict)
            or evidence.get("status") != "ok"
            or evidence.get("mode") != "measured"
        ):
            continue
        try:
            support = _real(
                (evidence.get("low_hz"), evidence.get("high_hz")), "effective band"
            )
        except ValueError:
            continue
        if not (
            0 < support[0] <= low < high <= support[1]
            and np.isfinite(member.dt)
            and member.dt > 0
            and high < 0.5 / member.dt
        ):
            continue
        trace = Seismogram(member)
        if bandpass:
            trace = mspass_filter(
                trace, "bandpass", freqmin=low, freqmax=high, zerophase=True
            )
        if not trace.dead() and np.isfinite(np.asarray(trace.data)).all():
            result.member.append(trace)
    if result.member:
        result.set_live()
    return result


def _beam_signature(sequence, *, allow_empty=False):
    signature = []
    for ensemble in sequence:
        if ensemble.dead() or not ensemble.member:
            raise ValueError("expected a live nonempty residual-component ensemble")
        rows = []
        for beam in ensemble.member:
            if (
                beam.dead()
                or not beam.time_is_relative()
                or not np.isfinite(beam.t0)
                or not np.isfinite(beam.dt)
                or beam.dt <= 0
                or beam.npts <= 0
                or not np.isfinite(np.asarray(beam.data)).all()
            ):
                raise ValueError(
                    "all bands require finite live beams on a relative clock"
                )
            has_dux, has_duy = beam.is_defined("dux"), beam.is_defined("duy")
            if has_dux != has_duy:
                raise ValueError("a beam needs both residual slowness components")
            dux, duy = (beam["dux"], beam["duy"]) if has_dux else (0.0, 0.0)
            if not np.isfinite([dux, duy]).all():
                raise ValueError("a beam requires finite residual slowness")
            rows.append(
                (
                    beam["ix1"],
                    beam["ix2"],
                    beam["gridid"],
                    dux,
                    duy,
                    beam.t0,
                    beam.dt,
                    beam.npts,
                )
            )
        signature.append(tuple(rows))
    if not signature and not allow_empty:
        raise ValueError("no residual components for this band")
    return signature


def migrate_bands(
    components,
    parent,
    incident,
    incident_slowness,
    s_perturbation,
    vp,
    vs,
    control,
    output_grid,
    *,
    event_id,
    grid_id,
    component=1,
    quadrature_components=None,
    solid_angle_cutoff=0.0,
    coverage_mode="shared",
):
    """Migrate each preshaped band with the existing signed native kernel.

    `components` maps each band label to the same ordered sequence of native
    residual-slowness beam ensembles, one ensemble per residual component.
    Input clocks, pseudostations, live folds and coverage must match. Values
    may differ by band. `component` selects native T/R/L (0/1/2). The output
    grid must be the common `GCLgrid3d` used for all images to be reduced.
    A quadrature mapping, if present, uses the same labels and geometry.
    Set `coverage_mode="per_band"` for independently stacked station subsets,
    including empty band sequences. Beams present in multiple bands must agree
    in clock at each pseudostation and residual slowness. Quadrature uses the
    same beams and migrated coverage as the signed component within its band.
    Each band uses its own native denominator where the solid angle exceeds
    `solid_angle_cutoff`. With matched normalization or PSF weighting enabled,
    the denominator includes GRT and, when enabled, the PSF factor.
    Returns one :class:`FrequencyStack` for the complete event. A component
    with invalid native ray diagnostics raises `MsPASSError`.
    """
    from pwmigpy.ccore.gclgrid import GCLvectorfield3d, extract_data_array
    from pwmigpy.ccore.pwmigcore import migrate_component

    if (
        not isinstance(component, Integral)
        or isinstance(component, (bool, np.bool_))
        or component not in (0, 1, 2)
    ):
        raise ValueError("component must be 0 (T), 1 (R), or 2 (L)")
    cutoff = _real(solid_angle_cutoff, "solid angle cutoff")
    if cutoff.ndim != 0 or cutoff < 0:
        raise ValueError("solid angle cutoff must be a nonnegative scalar")
    if not components:
        raise ValueError("no frequency bands")
    bands = tuple(components)
    bands_to_run = [tuple(components[key]) for key in bands]
    if quadrature_components is not None:
        if set(quadrature_components) != set(bands):
            raise ValueError("quadrature band labels differ")
        bands_to_run.extend(tuple(quadrature_components[key]) for key in bands)
    if coverage_mode not in ("shared", "per_band"):
        raise ValueError("coverage_mode must be 'shared' or 'per_band'")
    per_band = coverage_mode == "per_band"
    signatures = [_beam_signature(arm, allow_empty=per_band) for arm in bands_to_run]
    if per_band:
        clocks = {}
        for signature in signatures:
            for group in signature:
                for beam in group:
                    key, clock = beam[:5], beam[5:]
                    if clocks.setdefault(key, clock) != clock:
                        raise ValueError("shared beam clocks differ across bands")
        nband = len(bands)
        if (
            quadrature_components is not None
            and signatures[:nband] != signatures[nband:]
        ):
            raise ValueError("quadrature beam clocks or geometry differ within band")
    elif any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("band beam clocks or geometry differ")

    matched = weighting_mode(control) != "solid_angle"
    numerators, coverages = [], []
    for index, sequence in enumerate(bands_to_run):
        output = GCLvectorfield3d(output_grid, 6 if matched else 5)
        output.zero()
        band = bands[index % len(bands)]
        arm = "signed" if index < len(bands) else "quadrature"
        for beam_index, beam in enumerate(sequence):
            component_image = migrate_component(
                beam,
                parent,
                incident,
                incident_slowness,
                s_perturbation,
                vp,
                vs,
                control,
            )
            _validate_migration_component(
                component_image,
                f"event {event_id!r}, {arm} band {band!r}, beam {beam_index}",
            )
            output += component_image
        image = extract_data_array(output)
        angle = _real(image[..., 3], "native solid angle")
        denominator = angle
        if matched:
            denominator = _real(image[..., 5], "native matched denominator")
            denominator = np.where(angle > cutoff, denominator, 0)
        reference = index - len(bands) if per_band else 0
        if (not per_band and index > 0) or (per_band and index >= len(bands)):
            if not np.array_equal(coverages[reference], denominator):
                raise ValueError("native migrated band coverage differs")
        else:
            coverages.append(denominator)
        numerators.append(image[..., int(component)].copy())
    coverage = np.stack(coverages[: len(bands)]) if per_band else coverages[0]
    mask = coverage > (0.0 if matched else cutoff)
    supported = np.where(mask, coverage, 0)
    signed = np.where(mask, np.stack(numerators[: len(bands)]), 0)
    imag = (
        np.where(mask, np.stack(numerators[len(bands) :]), 0)
        if quadrature_components is not None
        else None
    )
    return FrequencyStack.from_event(
        bands,
        signed,
        supported,
        event_id=event_id,
        grid_id=grid_id,
        quadrature=imag,
    )


def fit_band_weights(
    sectors,
    baseline,
    bands,
    *,
    mask=None,
    center_axis=None,
    fit_gain=False,
):
    """Fit band mixing weights using only supplied training sectors.

    Each named band image is a full prediction including the baseline.
    For each training fold, predict its held sector's baseline from the
    other sectors' signed, coverage-normalized images. A common boolean
    mask is applied for scoring. For per-band weights, a voxel enters
    the regression only when every selected band and the baseline
    have positive illumination in both sides of that fold.
    Optional centering averages over one
    unbanded grid axis using the paired positive-coverage cells before
    applying the scoring mask. Depth-specific means therefore stay
    separate when centering a (node, depth) grid over axis zero.

    Average fold losses divided by their unadjusted prediction SSE. By
    default, fit nonnegative band weights whose sum is at most one. With
    fit_gain=True, optimize nonnegative coefficients on the baseline and
    all band predictions and report their sum separately as the gain.
    Report the scalar-only baseline fit under the same fold metric.

    Sectors must contain disjoint event IDs. For independent validation,
    users must hold out separate sectors and call this function only on
    the training set. The returned training loss describes fitting.
    """
    from scipy.optimize import minimize

    sectors = tuple(sectors)
    if len(sectors) < 2 or not all(isinstance(s, FrequencyStack) for s in sectors):
        raise ValueError("expected at least two training FrequencyStack sectors")
    names = sectors[0].bands
    grid = sectors[0].numerator.shape[1:]
    per_band = sectors[0].weight.ndim == sectors[0].numerator.ndim
    bands = tuple(bands) if not isinstance(bands, str) else (bands,)
    if (
        not bands
        or len(bands) != len(set(bands))
        or baseline in bands
        or baseline not in names
        or any(b not in names for b in bands)
    ):
        raise ValueError("select separate baseline and unique available bands")
    order = [names.index(baseline), *(names.index(b) for b in bands)]
    seen = set()
    for sector in sectors:
        if (
            sector.bands != names
            or sector.grid_id != sectors[0].grid_id
            or sector.numerator.shape[1:] != grid
            or sector.weight.shape != sectors[0].weight.shape
        ):
            raise ValueError("training sectors must share the same bands and grid")
        if not sector.event_ids or not seen.isdisjoint(sector.event_ids):
            raise ValueError("training sectors must have disjoint event IDs")
        seen.update(sector.event_ids)
    if center_axis is not None:
        if (
            not isinstance(center_axis, Integral)
            or isinstance(center_axis, (bool, np.bool_))
            or not -len(grid) <= center_axis < len(grid)
        ):
            raise ValueError("center_axis must identify one unbanded grid axis")
        center_axis %= len(grid)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype.kind != "b":
            raise ValueError("mask must be boolean")
        mask = np.broadcast_to(mask, grid)

    def terms(held, others):
        weight = sum(s.weight for s in others)
        held_weight = held.weight
        if per_band:
            weight, held_weight = weight[order], held_weight[order]
            paired = np.all((weight > 0) & (held_weight > 0), axis=0)
            observed_weight = held_weight[0]
        else:
            paired = (weight > 0) & (held_weight > 0)
            observed_weight = held_weight
        selected = paired if mask is None else paired & mask
        if not selected.any():
            raise ValueError("training fold has no paired support after masking")
        raw = sum(s.numerator[order] for s in others)
        maps = np.divide(raw, weight, out=np.zeros_like(raw), where=paired)
        observed = np.divide(
            held.numerator[order[0]], observed_weight, out=np.zeros(grid), where=paired
        )
        if center_axis is not None:
            count = np.maximum(paired.sum(axis=center_axis, keepdims=True), 1)
            maps -= maps.sum(axis=center_axis + 1, keepdims=True) / count
            observed -= observed.sum(axis=center_axis, keepdims=True) / count

        maps, observed = maps[:, selected], observed[selected]
        residual = observed - maps[0]
        scale = np.linalg.norm(residual)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("training fold needs positive unadjusted residual SSE")
        base, y = maps[0] / scale, observed / scale
        scalar = np.array([base @ base, base @ y, y @ y])
        if fit_gain:
            design, target = maps / scale, y
        else:
            design, target = (maps[1:] - maps[0]) / scale, residual / scale
        return (
            design @ design.T,
            design @ target,
            target @ target,
            scalar,
            dict(
                event_ids=tuple(sorted(held.event_ids)),
                paired_samples=int(selected.sum()),
                baseline_sse=float(scale**2),
            ),
        )

    folds = [
        terms(held, sectors[:i] + sectors[i + 1 :]) for i, held in enumerate(sectors)
    ]
    matrices, rhs, _, baseline_terms, _ = zip(*folds)
    H, b, scalar = (
        np.mean(values, axis=0) for values in (matrices, rhs, baseline_terms)
    )
    if not all(np.isfinite(v).all() for v in (H, b, scalar)):
        raise ValueError("nonfinite normalized band equations")

    def objective(m):
        return m @ H @ m - 2 * m @ b

    initial = np.zeros(len(b))
    constraints = ()
    if fit_gain:
        initial[0] = 1
    else:
        constraints = (
            {
                "type": "ineq",
                "fun": lambda m: 1 - m.sum(),
                "jac": lambda m: -np.ones_like(m),
            },
        )
    result = minimize(
        objective,
        initial,
        jac=lambda m: 2 * (H @ m - b),
        method="SLSQP",
        bounds=[(0, None)] * len(b),
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"band-weight fit failed: {result.message}")
    coefficients = np.maximum(result.x, 0)
    mass = coefficients.sum()
    if fit_gain:
        gain = float(mass)
        weights = coefficients / gain if gain else np.r_[1.0, np.zeros(len(bands))]
        baseline_weight, band_weights = weights[0], weights[1:]
    else:
        if mass > 1:
            coefficients /= mass
        gain, band_weights = 1.0, coefficients
        baseline_weight = max(0.0, 1 - coefficients.sum())

    base2, base_y, y2 = scalar
    baseline_gain = max(0.0, base_y / base2) if base2 > 0 else 1.0
    baseline_loss = max(0.0, y2 - 2 * baseline_gain * base_y + baseline_gain**2 * base2)
    diagnostics = []
    for h, rhs, residual, _, row in folds:
        loss = max(
            0.0, residual - 2 * coefficients @ rhs + coefficients @ h @ coefficients
        )
        diagnostics.append(dict(**row, training_loss_ratio=float(loss)))
    return dict(
        weights=dict(zip(bands, map(float, band_weights), strict=True)),
        baseline_weight=float(baseline_weight),
        gain=gain,
        baseline_only_gain=float(baseline_gain),
        baseline_only_loss_ratio=float(baseline_loss),
        training_loss_ratio=float(
            np.mean([d["training_loss_ratio"] for d in diagnostics])
        ),
        diagnostics=diagnostics,
    )
