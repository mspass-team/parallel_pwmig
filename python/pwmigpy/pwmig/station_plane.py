"""Damped, signed residual plane-wave decomposition on a constant aperture."""

import numpy as np
from mspasspy.ccore.seismic import TimeReferenceType
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

_APERTURE_KEY = "residual_psf_aperture"
_WORKSPACE_BYTES = 64 * 1024**2
_SPECTRA_BYTES = 512 * 1024**2


def _station_geometry(stations, beams, aperture):
    if not beams.live or not len(beams.member) or not all(b.live for b in beams.member):
        raise ValueError(
            "Station-plane decomposition requires a complete live beam grid"
        )
    first = beams.member[0]
    dt, start, count = first.dt, first.t0, first.npts
    if not (np.isfinite(dt) and dt > 0 and np.isfinite(start) and count > 0):
        raise ValueError("Invalid station-plane beam clock")
    width, cutoff = aperture.get_aperture(start), aperture.get_cutoff(start)
    if not (np.isfinite(width) and width > 0 and np.isfinite(cutoff) and cutoff > 0):
        raise ValueError("Aperture width and cutoff must be finite and positive")
    for lag in start + dt * np.arange(count):
        if aperture.get_aperture(lag) != width or aperture.get_cutoff(lag) != cutoff:
            raise ValueError(
                "Station-plane decomposition requires a time-invariant aperture"
            )

    if not beams.is_defined(_APERTURE_KEY) or not first.is_defined(_APERTURE_KEY):
        raise ValueError("Station-plane decomposition requires native aperture export")
    offsets = np.fromstring(beams[_APERTURE_KEY], sep=" ").reshape(-1, 2)
    nstations = len(stations.member)
    if offsets.shape != (nstations, 2) or not np.isfinite(offsets).all():
        raise ValueError("Invalid native station-plane aperture coordinates")
    masses = np.fromstring(first[_APERTURE_KEY], sep=" ")
    if (
        masses.shape != (nstations,)
        or not np.isfinite(masses).all()
        or np.any(masses < 0)
        or not np.isclose(masses.sum(), count, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("Invalid native station-plane aperture weights")
    residuals = []
    for beam in beams.member:
        if (beam.dt, beam.t0, beam.npts, beam.tref) != (
            dt,
            start,
            count,
            TimeReferenceType.Relative,
        ):
            raise ValueError("Mismatched station-plane beam sample clocks")
        if beam.is_defined("pwstack_support"):
            raise ValueError(
                "Station-plane decomposition requires complete beam support"
            )
        if beam.is_defined("residual_psf_weight") or beam.is_defined(
            "station_plane_damping"
        ):
            raise ValueError(
                "Station-plane decomposition requires unweighted native beams"
            )
        if not beam.is_defined(_APERTURE_KEY):
            raise ValueError(
                "Station-plane decomposition requires native aperture export"
            )
        beam_masses = np.fromstring(beam[_APERTURE_KEY], sep=" ")
        if beam_masses.shape != masses.shape or not np.array_equal(beam_masses, masses):
            raise ValueError(
                "Station-plane decomposition requires identical station support across beams"
            )
        residuals.append((beam["dux"], beam["duy"]))

    active = masses > 0
    members = [m for m, use in zip(stations.member, active, strict=True) if use]
    if not all(m.live and m.tref == TimeReferenceType.Relative for m in members):
        raise ValueError("Active stations must be live and on the relative clock")
    if any(
        m.is_defined("residual_psf_weight") or m.is_defined("station_plane_damping")
        for m in members
    ):
        raise ValueError("Station-plane decomposition requires original station traces")
    station_start, station_dt, station_count = (
        members[0].t0,
        members[0].dt,
        members[0].npts,
    )
    if (
        station_dt != dt
        or not np.isfinite(station_start)
        or station_count <= 0
        or any(
            (m.t0, m.dt, m.npts) != (station_start, station_dt, station_count)
            for m in members
        )
    ):
        raise ValueError("Mismatched station-plane station sample clocks")
    relative = (start - station_start) / dt
    index = round(relative)
    if abs(relative - index) > 1e-10:
        raise ValueError("Station and beam clocks must align on a common sample grid")
    residuals = np.asarray(residuals)
    if not np.isfinite(residuals).all():
        raise ValueError("Nonfinite residual slowness")
    # Check continuous steering support before rounding. Reject grids
    # whose steering matrix alone would exceed the workspace limit.
    if (
        len(members) * len(residuals) * np.dtype(np.complex128).itemsize * 3
        > _WORKSPACE_BYTES
    ):
        raise ValueError("Station-plane grid exceeds the single-frequency workspace")
    delays = offsets[active] @ residuals.T
    lo, hi = delays.min() / dt, delays.max() / dt
    if (
        not np.isfinite(lo)
        or not np.isfinite(hi)
        or index + min(lo, 0) < -1e-10
        or index + max(hi, 0) + count > station_count + 1e-10
    ):
        raise ValueError("Incomplete station support across the residual moveouts")
    # Full support makes the sum of each export row the output length.
    # The native coefficient in a single sample is therefore mass/count.
    return members, delays, masses[active] / masses.sum(), index, dt, count


def _solve_spectra(frequencies, delays, weights, spectra, damping):
    """Fit signed spectra using the smaller of beam- and station-side systems."""
    stations, modes = delays.shape
    size = min(stations, modes)
    # Budget for complex design, its adjoint, the Gram system and solver copies.
    per_frequency = 16 * (3 * stations * modes + 4 * size**2 + 6 * (stations + modes))
    chunk = _WORKSPACE_BYTES // per_frequency
    if not chunk:
        raise ValueError("Station-plane grid exceeds the single-frequency workspace")

    coefficients = np.empty((len(frequencies), modes, 3), dtype=np.complex128)
    sqrt_weight = np.sqrt(weights)
    for first in range(0, len(frequencies), chunk):
        stop = min(first + chunk, len(frequencies))
        design = np.exp(-2j * np.pi * frequencies[first:stop, None, None] * delays)
        if first == 0:
            design[0] = design[0].real
        if stop == len(frequencies):
            design[-1] = design[-1].real  # Even FFT length, so Nyquist is real.
        design *= sqrt_weight[None, :, None]
        target = spectra[first:stop] * sqrt_weight[None, :, None]
        adjoint = design.swapaxes(1, 2).conj()
        if modes <= stations:
            gram = adjoint @ design
            rhs = adjoint @ target
        else:
            gram = design @ adjoint
            rhs = target
        diagonal = np.arange(size)
        gram[:, diagonal, diagonal] += damping
        solution = np.linalg.solve(gram, rhs)
        batch = solution if modes <= stations else adjoint @ solution
        if not np.isfinite(batch).all():
            raise ValueError(
                "Station-plane decomposition produced nonfinite beam spectra"
            )
        coefficients[first:stop] = batch
    coefficients[[0, -1]] = coefficients[[0, -1]].real
    return coefficients


def _station_samples(member, count):
    samples = np.asarray(member.data)
    if samples.shape != (3, count) or not np.isfinite(samples).all():
        raise ValueError(
            "Station-plane decomposition requires finite 3C station samples"
        )
    return samples


def _ridge_press_scores(design, target, candidates):
    """Sum squared fixed-weight leave-one-station-out errors over a frequency block."""
    u, sigma, _ = np.linalg.svd(design, full_matrices=False)
    square = np.abs(u) ** 2
    projected = u.swapaxes(1, 2).conj() @ target
    if u.shape[1] == u.shape[2]:
        orthogonal_target, orthogonal_diagonal = 0.0, 0.0
    else:
        orthogonal_target = target - u @ projected
        orthogonal_diagonal = np.maximum(1.0 - square.sum(axis=2), 0.0)
    power = sigma**2
    scores = np.empty(len(candidates))
    for i, ridge in enumerate(candidates):
        # Evaluate the residual and 1 - leverage from the complementary
        # ridge factors, avoiding cancellation for nearly interpolating rows.
        remaining = ridge / (power + ridge)
        denominator = orthogonal_diagonal + np.sum(
            square * remaining[:, None, :], axis=2
        )
        if np.any(denominator <= np.finfo(float).tiny):
            scores[i] = np.inf
            continue
        residual = orthogonal_target + u @ (remaining[..., None] * projected)
        held_out = residual / denominator[..., None]
        scores[i] = np.vdot(held_out, held_out).real
    return scores


def select_station_plane_damping(
    stations,
    beams,
    aperture,
    frequency_band,
    candidates=(0.01, 0.05, 0.25, 1.25, 6.25, 31.25),
):
    """Select a ridge by fixed-weight leave-one-station-out prediction error.

    Use the native aperture export before decomposition. Frequency limits are
    in Hz and apply to unpadded, positive station Fourier bins. The real
    Nyquist bin is excluded. This function leaves all inputs unchanged and
    returns a float. Equal errors select the largest candidate.
    """
    members, delays, weights, _, dt, _ = _station_geometry(stations, beams, aperture)
    if len(members) < 2:
        raise ValueError("Damping selection requires at least two active stations")
    band = np.asarray(frequency_band, dtype=float)
    ridges = np.asarray(candidates, dtype=float)
    if band.shape != (2,) or not (0 <= band[0] < band[1] <= 0.5 / dt):
        raise ValueError("Damping selection band must lie within Nyquist")
    if (
        ridges.ndim != 1
        or not ridges.size
        or not np.isfinite(ridges).all()
        or np.any(ridges <= 0)
    ):
        raise ValueError("Damping candidates must be positive and finite")
    ridges = np.unique(ridges)

    count = members[0].npts
    frequencies = rfftfreq(count, dt)
    measured = (frequencies > 0) & (frequencies >= band[0]) & (frequencies <= band[1])
    if count % 2 == 0:
        measured[-1] = False
    frequencies = frequencies[measured]
    if not len(frequencies):
        raise ValueError(
            "No positive non-Nyquist station Fourier bins in the selection band"
        )
    nstation, nmodes = delays.shape
    if 16 * len(frequencies) * nstation * 3 > _SPECTRA_BYTES:
        raise ValueError(
            "Station-plane spectra exceed the memory limit for one aperture"
        )
    observed = np.empty((len(frequencies), nstation, 3), dtype=np.complex128)
    root = np.sqrt(weights)
    scale = 0.0
    for i, member in enumerate(members):
        selected = rfft(_station_samples(member, count))[:, measured].T
        observed[:, i] = root[i] * selected
        scale = max(scale, np.abs(observed[:, i]).max())
    if not np.isfinite(observed).all() or not np.isfinite(scale):
        raise ValueError(
            "Station-plane damping selection received nonfinite station spectra"
        )
    if scale == 0:
        return float(ridges[-1])
    observed.real /= scale
    observed.imag /= scale

    size = min(nstation, nmodes)
    per_frequency = 16 * (
        4 * nstation * nmodes + 3 * size**2 + 12 * (nstation + nmodes)
    )
    chunk = _WORKSPACE_BYTES // per_frequency
    if not chunk:
        raise ValueError("Station-plane grid exceeds the single-frequency workspace")
    scores = np.zeros(len(ridges))
    for first in range(0, len(frequencies), chunk):
        stop = min(first + chunk, len(frequencies))
        design = np.exp(-2j * np.pi * frequencies[first:stop, None, None] * delays)
        design *= root[None, :, None]
        scores += _ridge_press_scores(design, observed[first:stop], ridges)
    if not np.isfinite(scores).any():
        raise ValueError("No damping candidate has finite leave-one-station-out error")
    scores = np.where(np.isfinite(scores), scores, np.inf)
    return float(ridges[len(scores) - 1 - np.argmin(scores[::-1])])


def decompose_station_aperture(stations, beams, stackmute, aperture, damping):
    """Replace native beam samples in place with signed station-plane coefficients.

    Pass the input gather after native front-end mute and rotation, and the
    beam ensemble from `pwstack_ensemble(..., export_residual_psf_aperture=True)`.
    A positive damping is the ridge coefficient relative to unit aperture
    weight. The same native beam geometry and clock are used on return.
    """
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("Station-plane damping must be finite and positive")
    members, delays, weights, i0, dt, count = _station_geometry(
        stations, beams, aperture
    )
    nsamples = members[0].npts
    guard = int(np.ceil(np.max(np.abs(delays)) / dt)) + 1
    nfft = 2 * next_fast_len(max(nsamples, (nsamples + 2 * guard + 1) // 2))
    nfrequency = nfft // 2 + 1
    size = 16 * nfrequency * 3 * (len(members) + len(beams.member))
    if size > _SPECTRA_BYTES:
        raise ValueError(
            "Station-plane spectra exceed the memory limit for one aperture"
        )

    frequencies = rfftfreq(nfft, dt)
    left = (nfft - nsamples) // 2
    padded = np.zeros((3, nfft))
    spectra = np.empty((len(frequencies), len(members), 3), dtype=np.complex128)
    for i, member in enumerate(members):
        padded[:, left : left + nsamples] = _station_samples(member, nsamples)
        spectra[:, i] = rfft(padded).T
    coefficients = _solve_spectra(frequencies, delays, weights, spectra, damping)
    del spectra
    start = left + i0
    for i, beam in enumerate(beams.member):
        waveform = irfft(coefficients[:, i].T, n=nfft)
        np.asarray(beam.data)[:] = waveform[:, start : start + count]
        stackmute.apply(beam)
        beam["station_plane_damping"] = float(damping)
        beam.erase(_APERTURE_KEY)
    beams.erase(_APERTURE_KEY)
    return beams
