"""Estimate beam reliability from the observed spectrum and finite array response."""

import numpy as np
from scipy.optimize import nnls


def residual_psf_weights(
    offset_east_north_km,
    station_weights,
    residual_east_north_s_per_km,
    frequencies_hz,
    observed_beam_power,
    *,
    floor=0.05,
):
    """Return one positive weight per steering beam.

    Station weights can be shared by all beams or supplied as (beam, station).
    Observed power has shape (frequency, beam) and should cover the analyzed
    signal band. The fitting model is an incoherent sum of plane-wave powers
    plus spatially white receiver noise. Each plane wave illuminates every
    beam according to the power PSF of the sampled, weighted aperture.
    """
    offsets = np.asarray(offset_east_north_km, dtype=float)
    aperture = np.asarray(station_weights, dtype=float)
    residuals = np.asarray(residual_east_north_s_per_km, dtype=float)
    frequencies = np.asarray(frequencies_hz, dtype=float)
    power = np.asarray(observed_beam_power, dtype=float)
    if offsets.ndim != 2 or offsets.shape[1] != 2:
        raise ValueError("Station offsets must have shape (station, 2)")
    if residuals.ndim != 2 or residuals.shape[1] != 2 or not len(residuals):
        raise ValueError("Residual slownesses must have shape (beam, 2)")
    if aperture.shape == (len(offsets),):
        aperture = np.broadcast_to(aperture, (len(residuals), len(offsets)))
    if aperture.shape != (len(residuals), len(offsets)):
        raise ValueError(
            "Station weights must have shape (station,) or (beam, station)"
        )
    if frequencies.ndim != 1 or power.shape != (len(frequencies), len(residuals)):
        raise ValueError("Observed power must have shape (frequency, beam)")
    if (
        not all(
            np.isfinite(x).all()
            for x in (offsets, aperture, residuals, frequencies, power)
        )
        or np.any(frequencies <= 0)
        or np.any(power < 0)
        or np.any(aperture < 0)
        or np.any(aperture.sum(axis=1) <= 0)
        or not 0 < floor <= 1
    ):
        raise ValueError("Invalid residual PSF frequency, power, aperture, or floor")

    result = np.ones(len(residuals))
    peak_power = power.max(axis=1)
    valid = peak_power > 0
    if len(residuals) == 1 or not valid.any():
        return result
    power = power[valid]
    frequencies = frequencies[valid]
    aperture = aperture / aperture.sum(axis=1, keepdims=True)
    # Center coordinates without changing array power. The phase factor is
    # common to the stations for each steering/candidate pair.
    delays = (offsets - offsets[0]) @ residuals.T
    noise_gain = np.sum(aperture**2, axis=1)
    fit_design = []
    fit_power = []
    fit_scales = []
    for frequency, observed in zip(frequencies, power):
        phase = np.exp(2j * np.pi * frequency * delays)
        response = np.abs((aperture * phase.conj().T) @ phase) ** 2
        # Preserve relative spectral energy without allowing the largest
        # spectral bin to determine the entire fit by itself.
        scale = np.sqrt(observed.max() / peak_power.max())
        fit_scales.append(scale)
        fit_design.append(
            np.column_stack((response, noise_gain / noise_gain.max())) * scale
        )
        fit_power.append(observed / observed.max() * scale)

    design = np.concatenate(fit_design)
    observed = np.concatenate(fit_power)
    # The small ridge makes estimates deterministic when aperture columns
    # are nearly identical. The last coefficient models receiver noise.
    ridge = 1e-6 * np.linalg.norm(design, ord="fro")
    model, _ = nnls(
        np.vstack((design, ridge * np.eye(design.shape[1]))),
        np.pad(observed, (0, design.shape[1])),
    )
    fit_scales = np.asarray(fit_scales)
    response = np.asarray(fit_design)[..., :-1] / fit_scales[:, None, None]
    # If two candidate waves are indistinguishable at this aperture, their
    # shared power is evidence at both steering slownesses.
    equivalent = np.all(response >= 1.0 - 1e-6, axis=0)
    direct = equivalent @ model[:-1]
    if np.all(equivalent):
        return result
    predicted = (design @ model).reshape(power.shape)
    total = np.average(
        predicted / fit_scales[:, None], axis=0, weights=np.square(fit_scales)
    )
    np.divide(direct, total, out=result, where=total > 0)
    return np.clip(result, floor, 1.0)


def attach_residual_psf_weights(ensemble, frequency_band, floor):
    """Calculate and attach PSF weights to the live members of a pwstack gather."""
    beams = [beam for beam in ensemble.member if beam.live]
    if not beams:
        return ensemble
    aperture_geometry = np.fromstring(ensemble["residual_psf_aperture"], sep=" ")
    offsets = aperture_geometry.reshape((-1, 2))
    aperture = []
    residuals = []
    spectra = []
    frequencies = np.fft.rfftfreq(beams[0].npts, beams[0].dt)
    band = (frequencies >= frequency_band[0]) & (frequencies <= frequency_band[1])
    if not 0 < frequency_band[0] < frequency_band[1] <= 0.5 / beams[0].dt or not np.any(
        band
    ):
        raise ValueError(
            "PW stack frequency band must be positive, resolved, and within Nyquist"
        )
    taper = np.hanning(beams[0].npts)
    for beam in beams:
        aperture.append(np.fromstring(beam["residual_psf_aperture"], sep=" "))
        residuals.append((beam["dux"], beam["duy"]))
        spectrum = np.fft.rfft(np.asarray(beam.data) * taper, axis=-1)
        spectra.append(np.sum(np.abs(spectrum[:, band]) ** 2, axis=0))
    weights = residual_psf_weights(
        offsets,
        aperture,
        residuals,
        frequencies[band],
        np.asarray(spectra).T,
        floor=floor,
    )
    for beam, weight in zip(beams, weights):
        beam["residual_psf_weight"] = float(weight)
        beam.erase("residual_psf_aperture")
    ensemble.erase("residual_psf_aperture")
    return ensemble
