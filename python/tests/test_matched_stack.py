"""Joint native and Python regressions for the matched PW stack."""

import pickle

import numpy as np
import pytest

from pwmigpy.ccore.gclgrid import GCLscalarfield3d
from pwmigpy.ccore.pwmigcore import migrate_component
from pwmigpy.pwmig.gridstacker import normalize_by_solid_angle
from pwmigpy.pwmig.residual_psf import residual_psf_weights
from pwmigpy.pwmig.sensitivity import RayKernel
from test_native_beam_geometry import beams, ray_fixture, seismogram, slowness_matrix


@pytest.mark.parametrize("signed_kernel", [False, True])
def test_matched_native_denominator_and_pickle(signed_kernel):
    incident = np.array([0.048, -0.025])
    parent, _, _, vp, vs, control, timed = ray_fixture(incident, incident)
    incident_at_receivers = slowness_matrix(np.broadcast_to(incident, (5, 5, 2)))
    time = -2.0 + 0.05 * np.arange(2501)
    beam = seismogram(*incident, np.cos(0.2 * time))
    beam["dux"], beam["duy"] = 0.012, 0.004
    beam["pwstack_support"] = "-2 30 40 123"
    if signed_kernel:
        RayKernel([0.5, -1, 0.25], 0.05, [-1, 900], 0.225).attach(beam)

    def migrate():
        image = migrate_component(
            beams(beam),
            parent,
            timed,
            incident_at_receivers,
            GCLscalarfield3d(),
            vp,
            vs,
            control,
        )
        restored = pickle.loads(pickle.dumps(image))
        for k in range(image.n3):
            np.testing.assert_array_equal(
                image.get_value(2, 2, k), restored.get_value(2, 2, k)
            )
        return np.asarray([restored.get_value(2, 2, k) for k in range(image.n3)])

    legacy = migrate()
    assert legacy.shape[1] == 5
    control["use_matched_stack_normalization"] = True
    matched = migrate()
    assert matched.shape[1] == 6
    np.testing.assert_allclose(matched[:, :5], legacy, rtol=1e-13)
    assert np.any(matched[:, 5] > 0) and np.any(matched[:, 5] == 0)
    np.testing.assert_array_equal(matched[:, 5], legacy[:, 3] * legacy[:, 4])
    control["use_matched_stack_normalization"] = False
    control["use_residual_psf_weighting"] = True
    beam["residual_psf_weight"] = 0.25
    adaptive = migrate()
    np.testing.assert_array_equal(adaptive[:, 3:5], matched[:, 3:5])
    np.testing.assert_allclose(adaptive[:, :3], matched[:, :3] * 0.25, rtol=1e-13)
    np.testing.assert_array_equal(adaptive[:, 5], matched[:, 5] * 0.25)
    control["transverse_guard_km"] = 85.0
    from pwmigpy.pwmig._stack_mode import weighting_mode

    assert weighting_mode(control) == "residual_psf_transverse_85.0km"
    guarded = migrate()
    np.testing.assert_array_equal(guarded[:, 3:5], adaptive[:, 3:5])
    assert np.any(guarded[:, 5] < adaptive[:, 5])
    np.testing.assert_array_equal(guarded[:, 5] > 0, adaptive[:, 5] > 0)
    np.testing.assert_allclose(
        guarded[:, :3] * adaptive[:, 5:], adaptive[:, :3] * guarded[:, 5:]
    )
    control["preserve_polarized_shear"] = True
    assert weighting_mode(control) == "residual_psf_polarized_85.0km"
    protected = migrate()
    assert np.sum(protected[:, 5]) >= np.sum(guarded[:, 5])
    control["preserve_polarized_shear"] = False
    control["transverse_guard_km"] = 0.0
    normalized, inverse = normalize_by_solid_angle(adaptive[None, None], 0)
    assert np.array_equal(inverse.mask.ravel(), adaptive[:, 5] == 0)
    expected = np.divide(
        matched[:, :3],
        matched[:, 5, None],
        out=np.zeros_like(matched[:, :3]),
        where=matched[:, 5, None] > 0,
    )
    np.testing.assert_allclose(normalized[0, 0], expected)


def test_broadband_psf_distinguishes_off_axis_wave_and_monochromatic_alias():
    # A periodic 100 km receiver spacing aliases 0.01 s/km at 1 Hz.
    # The coherent wave is off-axis and 0.67 Hz separates it from zero.
    coordinates = np.array([(x * 100, y * 80) for x in range(4) for y in range(3)])
    residuals = np.array([[0, 0], [0.01, 0], [-0.006, 0.009]])
    frequencies = np.array([0.67, 1.0])
    station_weights = np.arange(1, 13)
    phase = coordinates @ (residuals - residuals[1]).T
    power = np.asarray(
        [
            np.abs(
                np.average(
                    np.exp(2j * np.pi * f * phase), axis=0, weights=station_weights
                )
            )
            ** 2
            for f in frequencies
        ]
    )
    assert power[1, 0] == pytest.approx(power[1, 1])
    confidence = residual_psf_weights(
        coordinates, station_weights, residuals, frequencies, power
    )
    assert confidence[1] > 0.99
    assert 0 < confidence[0] < 0.1
    assert 0 < confidence[2] < 0.1
    flipped = residual_psf_weights(
        coordinates, station_weights, -residuals, frequencies, power
    )
    np.testing.assert_allclose(confidence, flipped)


def test_single_receiver_has_no_slowness_discrimination():
    np.testing.assert_array_equal(
        residual_psf_weights([[0, 0]], [1], [[0, 0], [0.01, 0]], [0.5], [[1, 1]]),
        [1, 1],
    )


def test_aperture_preserves_signed_constant_and_missing_cells():
    from pwmigpy.pwmig.raytrace import project_ray_aperture

    stencil = [[1, 2, 0], [0, 0.5, 0], [0, 0, 0]]
    weight = np.array([2., 1., 3.])
    signal = np.array([-1., 2., 0.])
    signed, mass = project_ray_aperture(stencil, weight[:, None] * signal, weight)
    np.testing.assert_allclose(mass, [2., 4.5, 0.])
    np.testing.assert_allclose(signed, mass[:, None] * signal)


def test_directional_path_elimination_matches_dense_ridge():
    from pwmigpy.pwmig.raytrace import separate_directional_paths

    rotations = [np.eye(3), np.roll(np.eye(3), 1, axis=0), np.eye(3)[::-1]]
    x = np.array([1., -2., 3.])
    path = np.array([4., -2., -2.])
    data = np.array([x + r @ path for r in rotations])
    result, nuisance, _ = separate_directional_paths(
        data[..., None], np.ones((*data.shape, 1)), rotations, damping=0.1
    )
    design = np.vstack([np.hstack([np.eye(3), r]) for r in rotations])
    penalty = np.diag([0.] * 3 + [0.1] * 3)
    expected = np.linalg.solve(design.T @ design + penalty, design.T @ data.ravel())
    np.testing.assert_allclose(np.r_[result[:, 0], nuisance[:, 0]], expected)


def test_station_detail_preserves_plane_and_gates_noise():
    from pwmigpy.pwmig.raytrace import station_residual_image

    def project(x, noise):
        return station_residual_image(
            [[1, 1]], x, noise, np.eye(2), gain=2.0, fraction=0.5
        )[0]

    np.testing.assert_allclose(project([[3], [3]], [[0], [0]]), 0)
    np.testing.assert_allclose(project([[3], [1]], [[0], [0]]), [1, -1])
    np.testing.assert_allclose(project([[3], [1]], [[1], [-1]]), 0)


def test_station_detail_gate_excludes_whole_sector_and_missing_peers():
    from pwmigpy.pwmig.raytrace import directional_detail_weights

    x = np.array([[9., 9., 9.], [-3., 5., 1.], [1., 1., 1.], [1., -1., 1.]])
    w = np.ones_like(x)
    w[-1, -1] = 0

    def gate(radius):
        return directional_detail_weights(x, w, [0, 0, 1, 2], half_window=radius)[0]

    np.testing.assert_allclose(gate(0), [1., 0., 0.])
    x[:2] *= 1.e12
    np.testing.assert_allclose(gate(0), [1., 0., 0.])
    np.testing.assert_allclose(gate(1), 0., atol=1.e-14)
