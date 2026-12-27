"""Physical response normalization, native precision projection and gap guard."""

import numpy as np
import pytest

from pwmigpy.ccore.gclgrid import GCLscalarfield3d
from pwmigpy.pwmig.sensitivity import RayKernel, RayNoiseWhitening

from test_native_beam_geometry import ray_fixture, seismogram


def test_calibrated_kernel_preserves_signed_units_and_white_native_result():
    dt = 0.05
    incident = (0.048, -0.025)
    parent, _, ray, vp, vs, cfg, timed = ray_fixture(incident, incident)
    t = -2.0 + dt * np.arange(2501)
    pulse = np.array([0.25, -1.0, 0.5])
    ref = np.array([2.0, -3.0, 4.0])
    step = 0.125

    def run(kernel):
        beam = seismogram(*incident, np.cos(t))
        kernel.attach(beam)
        result = timed.migrate(beam, parent, ray, GCLscalarfield3d(), vp, vs, cfg)
        assert result.live
        return np.asarray(result.migrated_data).copy(), np.asarray(result.domega).copy()

    calibrated = RayKernel.from_injections(
        ref + step * pulse,
        ref - step * pulse,
        step,
        dt,
        whitening=RayNoiseWhitening([1.0], dt),
    )
    for actual, expected in zip(
        run(calibrated), run(RayKernel(pulse, dt)), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="positive physical step"):
        RayKernel.from_injections(ref, ref, 0.0, dt)


def test_native_whitening_matches_independent_finite_precision_and_gap_guard():
    dt = 0.05
    incident = (0.048, -0.025)
    parent, _, ray, vp, vs, cfg, timed = ray_fixture(incident, incident)
    t = -2.0 + dt * np.arange(2501)
    wave = np.cos(t * 0.51) + 0.3 * np.sin(t * 2.0)
    pulse = np.array([0.4, -1.0, 0.7])
    fir = np.array([-0.2, 1.1, -0.2])
    whiten = RayNoiseWhitening(fir, dt)
    trial = seismogram(*incident, wave)
    trial["pwstack_support"] = "-2 30 40 123"
    RayKernel(pulse, dt, whitening=whiten).attach(trial)

    oracle = seismogram(
        *incident, fir[0] * wave[:-2] + fir[1] * wave[1:-1] + fir[2] * wave[2:]
    )
    oracle.t0 += dt
    oracle["pwstack_support"] = "-1.95 29.95 40.05 122.95"
    convolution = np.zeros((5, 3))
    for i in range(3):
        convolution[i : i + 3, i] = fir
    RayKernel(convolution @ pulse, dt).attach(oracle)
    for beam in (trial, oracle):
        assert beam.npts == len(t) - 2 and beam.t0 == -2.0 + dt
    args = (parent, ray, GCLscalarfield3d(), vp, vs, cfg)
    a, b = (timed.migrate(beam, *args) for beam in (trial, oracle))
    assert a.live and b.live
    assert (np.asarray(a.domega) > 0.0).any() and (np.asarray(a.domega) == 0.0).any()
    for name in ("migrated_data", "domega", "dweight"):
        np.testing.assert_allclose(
            np.asarray(getattr(a, name)),
            np.asarray(getattr(b, name)),
            rtol=1e-12,
            atol=1e-13,
        )


def test_estimated_white_precision_keeps_variance_units():
    noise = np.tile([-2.0, 2.0], 64)
    white = RayNoiseWhitening.from_pre_p(noise, 0.05, shrinkage=1.0)
    np.testing.assert_array_equal(white.taps, [0.5])


def test_reliable_band_whitening_avoids_fitting_missing_spectrum():
    dt = 0.05
    t = dt * np.arange(1400)
    rng = np.random.default_rng(28660)
    frequencies = np.linspace(0.064, 0.12, 19)
    phases = rng.uniform(0.0, 2.0 * np.pi, (24, len(frequencies), 1))
    noise = np.sin(2.0 * np.pi * frequencies[:, None] * t + phases).sum(axis=1)
    plain = RayNoiseWhitening.from_pre_p(noise, dt, half_width=160)
    explicit = RayNoiseWhitening.from_pre_p(
        noise, dt, half_width=160, reliable_band_hz=None
    )
    np.testing.assert_array_equal(plain.taps, explicit.taps)

    band = RayNoiseWhitening.from_pre_p(
        noise, dt, half_width=160, reliable_band_hz=(0.064, 0.12)
    )
    np.testing.assert_array_equal(band.taps, band.taps[::-1])
    np.testing.assert_array_equal(band.taps[[0, -1]], 0.0)
    frequencies = np.fft.rfftfreq(4096, dt)
    within = (frequencies >= 0.064) & (frequencies <= 0.12)
    transfer = abs(np.fft.rfft(band.taps, 4096))
    assert np.abs(transfer).max() < 2.0 * np.median(transfer[within])
    with pytest.raises(ValueError, match="reliable_band_hz"):
        RayNoiseWhitening.from_pre_p(noise, dt, reliable_band_hz=(0.12, 0.064))
