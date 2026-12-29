"""Analytic kinematics and signed gain checks for layered Ps geometry."""

import numpy as np
import pytest

from pwmigpy.pwmig import ps_scattering
from pwmigpy.pwmig.sensitivity import ps_log_vs_sensitivity


def _geometry(stations, depths, p, model, *, image=(0.0, 0.0), area=1.0, **controls):
    return ps_scattering.layered_ps_geometry(
        stations, image, depths, p, *model, cell_area_km2=area, **controls
    )


def test_homogeneous_planar_stationary_phase_recovers_sv():
    depth, p, vp, vs, area = 62.0, 0.057, 8.0, 4.6, 2500.0
    qp, qs = np.sqrt(1.0 / np.array([vp, vs]) ** 2 - p**2)
    lag, gain = _geometry(
        [[depth * p / qs, 0.0]], [depth], [p, 0.0], ([0.0], [vp], [vs]), area=area
    )
    # Radial and tangential eigenvalues of x'(ps) are z/(Vs² qS³) and z/qS.
    planar_gain = (gain.item() / area) * 2 * np.pi * depth / (vs * qs**2)
    assert planar_gain == pytest.approx(ps_log_vs_sensitivity(p, vp, vs), abs=2e-15)
    assert lag.item() == pytest.approx(depth * (qs - qp), abs=2e-14)


def test_layered_snell_kinematics_and_signed_incident_shift():
    tops = [0.0, 22.0, 58.0]
    vp, vs = np.array([7.1, 7.8, 8.3]), np.array([3.9, 4.5, 4.9])
    depth, incident_p, outgoing_p = 83.0, 0.06, 0.074
    thickness = np.diff(np.r_[tops, depth])
    qs, qp = np.sqrt(vs**-2 - outgoing_p**2), np.sqrt(vp**-2 - incident_p**2)
    distance = thickness @ (outgoing_p / qs)
    travel = thickness @ (1.0 / (vs**2 * qs))
    lag, gain = _geometry(
        [[distance, 0.0], [-distance, 0.0]],
        [depth],
        [incident_p, 0.0],
        (tops, vp, vs),
        image=np.zeros((1, 1, 2)),
    )
    assert lag.shape == gain.shape == (2, 1, 1, 1)
    expected = travel - thickness @ qp + incident_p * np.array([-distance, distance])
    np.testing.assert_allclose(lag[:, 0, 0, 0], expected, rtol=0.0, atol=2e-11)
    assert gain[0, 0, 0, 0] > 0


def test_sh_mirror_sign_and_rotation_covariance():
    model = ([0.0, 20.0], [7.0, 8.0], [4.0, 4.5])
    station = np.array([[15.0, 12.0], [15.0, -12.0], [15.0, 0.0]])
    p = np.array([0.045, 0.0])
    lag, gain = _geometry(station, [58.0], p, model, component="SH")
    assert gain[0, 0] != 0.0
    assert gain[0, 0] == pytest.approx(-gain[1, 0], rel=2e-13)
    assert gain[2, 0] == 0.0
    c, s = np.cos(0.43), np.sin(0.43)
    rotation = np.array([[c, s], [-s, c]])
    rotated_p = np.broadcast_to(p @ rotation, station.shape)
    rot_lag, rot_gain = _geometry(
        station @ rotation, [58.0], rotated_p, model, component="SH"
    )
    np.testing.assert_allclose(rot_lag, lag, rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(rot_gain, gain, rtol=2e-14, atol=1e-18)


def test_zero_depth_normal_incidence_and_zero_phase_slope():
    depth, vp, vs, p = 62.0, 8.0, 4.6, 0.052
    qp = np.sqrt(vp**-2 - p**2)
    zero_slope_ps = np.sqrt(vs**-2 - qp**2)
    station = [[0.0, 0.0], [20.0, 0.0], [depth * zero_slope_ps / qp, 0.0]]
    model = ([0.0], [vp], [vs])
    lag, gain = _geometry(station, [0.0, depth], [[0, 0], [0, 0], [p, 0]], model)
    np.testing.assert_array_equal(lag[:, 0], 0.0)
    np.testing.assert_array_equal(gain[:, 0], 0.0)
    assert gain[1, 1] != 0.0
    np.testing.assert_array_equal(gain[[0, 2], 1], 0.0)
    assert lag[2, 1] > 0.0


def test_aperture_tapers_gain_but_preserves_lag():
    depth, p, vs = 25.0, 0.048, 4.0
    qs = np.sqrt(vs**-2 - p**2)
    stations = [[depth * p / qs, 0.0], [0.0, 0.0], [-2 * depth * p / qs, 0.0]]
    args = (stations, [depth], [p, 0.0], ([0.0], [8.0], [vs]))
    lag, gain = _geometry(*args)
    tapered_lag, tapered_gain = _geometry(*args, max_residual_s_km=0.06)
    np.testing.assert_array_equal(lag, tapered_lag)
    assert np.all(gain != 0.0)
    np.testing.assert_allclose(tapered_gain[:, 0], gain[:, 0] * [1.0, 0.75, 0.0])


def test_exact_layer_top_spreading_grazing_and_evanescence():
    depth, vp_below, vs_above, vs_below = 45.0, 8.1, 4.15, 4.7
    x, p = 16.0, 0.04
    radius = np.hypot(depth, x)
    ps = x / (vs_above * radius)
    qs = np.sqrt(np.array([vs_above, vs_below]) ** -2 - ps**2)
    qp = np.sqrt(vp_below**-2 - p**2)
    sv_receiver = vs_above * np.array([np.sqrt(vs_above**-2 - p**2), p])
    sv_emerged = vs_above * np.array([qs[0], ps])
    sv_scattered = vs_below * np.array([qs[1], ps])
    s_p, s_s = np.array([p, -qp]), np.array([ps, -qs[1]])
    radiation = 2 * vp_below * (sv_receiver @ sv_emerged) * (sv_scattered @ s_p)
    radiation *= s_s @ s_p
    expected = radiation / (2 * np.pi * (qs[1] - qp)) * qs[0] / (radius * qs[1])

    near_ps = np.sqrt(1.0 - 0.003**2) / vs_below
    near_x = depth * near_ps / np.sqrt(vs_above**-2 - near_ps**2)
    stations = [[x, 0.0], [near_x, 0.0], [550.0, 0.0], [0.0, 0.0]]
    incident = [[p, 0.0]] * 3 + [[0.13, 0.0]]
    model = ([0.0, depth], [7.8, vp_below], [vs_above, vs_below])
    lag, gain = _geometry(stations, [depth], incident, model)
    assert gain[0, 0] == pytest.approx(expected, rel=2e-14)
    assert lag[1, 0] > 0.0 and gain[1, 0] == 0.0  # Propagating, near grazing.
    np.testing.assert_array_equal(lag[2:], 0.0)  # Evanescent S or P, respectively.
    np.testing.assert_array_equal(gain[2:], 0.0)


def test_cached_radial_interpolation_matches_exact_rays(monkeypatch):
    tops = np.arange(45, dtype=float) * 3.0
    vs = 4.4 - 0.2 * np.cos(tops / 31.0)  # Include a velocity reversal.
    station = np.column_stack((np.linspace(-98, 77, 8), np.linspace(-57, 102, 8)))
    phase = np.linspace(0.0, 4.5, 72)
    image = np.column_stack((118.0 * np.cos(phase), 75.0 * np.sin(phase)))
    args = (station, [61.0, 128.5], [0.033, -0.041], (tops, 1.8 * vs, vs))
    controls = dict(image=image, area=80.0, max_residual_s_km=0.09)
    tables = []
    factory = ps_scattering._ray_table

    def observe(*args):
        table = factory(*args)
        tables.append(table)
        return table

    monkeypatch.setattr(ps_scattering, "_ray_table", observe)
    lag, gain = _geometry(*args, **controls)
    assert len(tables) == 2 and all(table is not None for table in tables)
    monkeypatch.setattr(ps_scattering, "_ray_table", lambda *args: None)
    exact_lag, exact_gain = _geometry(*args, **controls)
    np.testing.assert_allclose(lag, exact_lag, rtol=0.0, atol=1.1e-7)
    np.testing.assert_allclose(gain, exact_gain, rtol=3e-6, atol=2e-9)


def test_positive_centered_temporal_derivative_extends_zero_support():
    response = ps_scattering.ps_boundary_wavelet([-0.1, 0.2, 1.0, 0.2, -0.1], 0.5)
    expected = [-0.1, 0.2, 1.1, 0.0, -1.1, -0.2, 0.1]
    np.testing.assert_allclose(response, expected, rtol=0.0, atol=2e-16)


def test_paired_response_preserves_station_clocks_and_derives_both_terms():
    from pwmigpy.pwmig.kirchhoff import PsKirchhoff

    p = np.array([[0.04, 0.0], [0.05, 0.0]])
    stations = [[15.0, -22.0], [-6.0, 13.0]]
    model = [0.0, 40.0], [7.5, 8.0], [4.2, 4.7]
    args = (stations, np.zeros((1, 1, 2)), [30.0, 59.0], p, *model)
    options = dict(dt=0.1, cell_area_km2=20.0, wavelet=[[0.15, 1.0, 0.3], [-0.7]])
    lag, gain = ps_scattering.layered_ps_geometry(*args, cell_area_km2=20.0)
    qs, qp = (np.sqrt(np.array(v) ** -2 - p[:, :1] ** 2) for v in (model[2], model[1]))
    reference = (qs - qp) @ np.array([[30.0, 40.0], [0.0, 19.0]])
    delay = np.maximum(lag - reference[:, None, None, :], 0.0)
    starts, volume = [-0.4, -0.1], np.array([[[-1.0, 0.7]]])
    for f in (None, 0.045):
        a = 2 * np.pi * (f or 0.0)
        pulses = [
            ps_scattering.ps_boundary_wavelet(w, 0.1) + a * np.pad(w, 1)
            for w in options["wavelet"]
        ]
        expected = PsKirchhoff(lag, gain * np.exp(-a * delay), pulses, 0.1, starts, 150)
        actual = ps_scattering.layered_ps_kirchhoff(
            *args, t0=starts, npts=150, excess_lag_decay_hz=f, **options
        )
        assert np.any(expected.forward(volume))
        np.testing.assert_allclose(actual.forward(volume), expected.forward(volume))
        np.testing.assert_allclose(actual.illumination(), expected.illumination())


def test_compensated_aperture_reduces_complex_plane_transfer_error():
    z, p, vp, vs = 620.0, 0.055, 9.2, 5.05
    qp, qs = np.sqrt(np.array([vp, vs]) ** -2 - p**2)
    axis = np.arange(-700.0, 701.0, 20.0)
    xy = np.stack(np.meshgrid(axis - z * p / qs, axis, indexing="ij"), axis=-1)
    time = -3.0 + 0.1 * np.arange(1251)
    u = 0.1 * np.arange(-90, 91)
    envelope = (np.pi * 0.125 * u) ** 2
    pulse = (1.0 - 2.0 * envelope) * np.exp(-envelope)
    phase = np.exp(-2j * np.pi * 0.09 * (time - z * (qs - qp)))
    ref = ps_log_vs_sensitivity(p, vp, vs) * (
        np.interp(time - z * (qs - qp), u, pulse, left=0, right=0) @ phase
    )
    geometry = ([[0.0, 0.0]], xy, [z], [p, 0.0], [0.0], [vp], [vs])
    options = dict(
        wavelet=pulse,
        dt=0.1,
        t0=time[0],
        npts=len(time),
        cell_area_km2=400.0,
        max_residual_s_km=0.068,
    )

    def error(f):
        op = ps_scattering.layered_ps_kirchhoff(
            *geometry, excess_lag_decay_hz=f, **options
        )
        return abs((op.forward(np.ones(op.grid_shape))[0] @ phase) / ref - 1.0)

    assert error(0.045) < min(0.25, error(None))
