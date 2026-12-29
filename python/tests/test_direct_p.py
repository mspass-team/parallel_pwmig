import numpy as np
from numpy.testing import assert_allclose

from pwmigpy.pwmig.direct_p import direct_p_residual, fit_phase_screen, measure_direct_p


def stations():
    axis = np.arange(-180, 181, 60)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def test_signed_pick_residual_and_elevation_units():
    t = -200.0 + np.arange(6401) * 0.05
    delays = np.array([-0.6, -0.4, -0.2, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6])
    x = t[None, :] - 2.0 - delays[:, None]
    w = (1 - 2 * (np.pi * 0.24 * x) ** 2) * np.exp(-((np.pi * 0.24 * x) ** 2))
    w += np.random.default_rng(8).normal(0, 0.002, w.shape)
    picked = measure_direct_p(w, -200.0, 0.05, template_mask=np.arange(len(w)) < 8)
    assert_allclose(picked.delay_s, delays, atol=0.18)
    result = direct_p_residual(1e9 + 0.2, picked.delay_s, 1e9, elevation_km=0.58)
    assert_allclose(result, 0.1 + picked.delay_s, atol=1e-7)


def test_strict_screen_keeps_centered_affine_and_aperture():
    xy = stations()
    slope = np.array([0.002, -0.0015])
    y = 1.2 + xy @ slope
    y[-1] += 10.0
    fit = fit_phase_screen(xy, y, center_km=[0.0, 0.0])
    # The uncertainty proxy must use the weights of the actual solve.
    residual = y - fit.offset_s - fit.predict(xy).phase_s
    assert_allclose(residual * fit.weights, 0.35 * fit.coefficients[:-2], atol=1e-12)
    q = np.array([[0.0, 0.0], [70.0, -40.0], [1000.0, 1000.0]])
    r = fit.predict(q)
    assert r.supported.tolist() == r.measured_support.tolist() == [True, True, False]
    assert_allclose(r.phase_s[:2], q[:2] @ slope, atol=0.03)
    assert_allclose(r.slowness_s_km[:2], np.tile(slope, (2, 1)), atol=0.00025)
    assert r.phase_s[0] == 0 and np.isnan(r.uncertainty_s[-1])


def test_kriging_gradient_datum_invariance_and_exterior_decay():
    xy = stations()
    y = 1.4 + 0.4 * np.exp(-0.5 * np.sum((xy / 80.0) ** 2, axis=1))
    fit = fit_phase_screen(xy, y, continuation="kriging")
    alt = fit_phase_screen(xy, y + 20.0, continuation="kriging", center_km=[45.0, 0.0])
    q = np.array([[45.0, 10.0], [178.0, 9.0], [182.0, 9.0], [1000.0, 1000.0]])
    r = fit.predict(q)
    assert r.supported.all()
    assert r.measured_support.tolist() == [True, True, False, False]
    assert np.isnan(r.uncertainty_s[~r.measured_support]).all()
    assert_allclose(alt.offset_s - fit.offset_s, 20.0, atol=1e-12)
    assert_allclose(alt.predict(q).phase_s, r.phase_s, atol=1e-12)
    for direction in np.eye(2):
        h = 1.0e-3 * direction
        numeric = (fit.predict(q + h).phase_s - fit.predict(q - h).phase_s) / 2.0e-3
        assert_allclose(numeric, r.slowness_s_km @ direction, atol=1e-8)
    assert abs(r.phase_s[-1]) < 1e-12
    assert np.linalg.norm(r.slowness_s_km[-1]) < 1e-12
