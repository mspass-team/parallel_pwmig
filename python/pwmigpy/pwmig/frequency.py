"""Signed, frequency-resolved whole-event PWMIG attributes."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class FrequencyImages:
    """Arrays on the caller's common migration grid.

    Image arrays are shaped (band, *grid). Coverage and event counts use
    *grid. Undefined image values are NaN.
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
    the same solid-angle grid for every frequency band. Call :meth:`merge`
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
        normalization, shaped (band, *grid). `weight` is a single shared
        solid-angle array with shape *grid and zero for unsupported cells.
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
        if w.ndim < 1 or not w.size or signed.shape != (len(bands), *w.shape):
            raise ValueError("image and shared coverage shapes differ")
        if np.any(w < 0):
            raise ValueError("coverage must be nonnegative")
        usable = w > 0
        if np.any(signed[:, ~usable]):
            raise ValueError("unsupported cells must have zero numerator")
        imag = None if quadrature is None else _real(quadrature, "quadrature numerator")
        if imag is not None and (
            imag.shape != signed.shape or np.any(imag[:, ~usable])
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


def _beam_signature(sequence):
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
    if not signature:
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
):
    """Migrate each preshaped band with the existing signed native kernel.

    `components` maps each band label to the same ordered sequence of native
    residual-slowness beam ensembles, one ensemble per residual component.
    Input clocks, pseudostations, live folds and coverage must match. Values
    may differ by band. `component` selects native T/R/L (0/1/2). The output
    grid must be the common `GCLgrid3d` used for all images to be reduced.
    A quadrature mapping, if present, uses the same labels and geometry.
    Native solid angles at or below `solid_angle_cutoff` are masked for all
    bands, matching normalization on the positive-coverage part of the
    grid. Returns one :class:`FrequencyStack` for the complete event.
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
    signature = _beam_signature(bands_to_run[0])
    if any(_beam_signature(arm) != signature for arm in bands_to_run[1:]):
        raise ValueError("band beam clocks or geometry differ")

    numerators = []
    coverage = None
    for sequence in bands_to_run:
        output = GCLvectorfield3d(output_grid, 5)
        output.zero()
        for beam in sequence:
            output += migrate_component(
                beam,
                parent,
                incident,
                incident_slowness,
                s_perturbation,
                vp,
                vs,
                control,
            )
        image = extract_data_array(output)
        if coverage is None:
            coverage = image[..., 3].copy()
        elif not np.array_equal(coverage, image[..., 3]):
            raise ValueError("native migrated band coverage differs")
        numerators.append(image[..., int(component)].copy())
    _real(coverage, "native solid angle")
    mask = coverage > cutoff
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
