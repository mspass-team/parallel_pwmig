"""Regressions for residual slowness and ray-grid accumulation."""

import numpy as np
import pytest
from mspasspy.ccore.seismic import SeismogramEnsemble
from mspasspy.ccore.utility import ErrorSeverity, MsPASSError, dmatrix

from pwmigpy.ccore.gclgrid import (
    Cartesian_point,
    DoubleVector,
    GCLgrid3d,
    GCLscalarfield3d,
    GCLvectorfield3d,
)
from pwmigpy.ccore.pwmigcore import (
    Build_GCLraygrid,
    ReceiverTimedPGrid,
    migrate_component,
    migrate_one_seismogram,
)
from test_incident_slowness import (
    LOCATION,
    geometry_for_ray,
    incident_grid,
    seismogram,
    slowness_matrix,
)


def beams(data):
    ensemble = SeismogramEnsemble(1)
    ensemble.member.append(data)
    ensemble.set_live()
    return ensemble


def ray_fixture(incident, outgoing, dt=0.45, depth=760.0):
    parent, pg, _, vp, vs, cfg = geometry_for_ray(*incident)
    cfg["maximum_depth"] = depth
    cfg["maximum_time_lag"] = 130.0
    cfg["data_sample_interval"] = dt / 2
    s = Build_GCLraygrid(
        parent,
        slowness_matrix(np.broadcast_to(outgoing, (5, 5, 2))),
        vs,
        depth,
        260.0,
        dt,
    )
    x, y = np.indices((pg.n1, pg.n2)) - pg.n1 // 2
    timed = ReceiverTimedPGrid(pg, 85 * (incident[0] * x + incident[1] * y))
    return parent, pg, s, vp, vs, cfg, timed


def test_solid_angle_bundle_is_centered_on_the_outgoing_s_slowness():
    incident = np.array([0.048, -0.025])
    outgoing = np.array([0.079, 0.016])
    parent, pg, s, vp, vs, cfg, timed = ray_fixture(incident, outgoing)
    args = (GCLscalarfield3d(), vp, vs, cfg)
    wave = np.exp(-0.5 * ((np.arange(2501) * 0.05 - 48) / 1.5) ** 2)
    baseline = seismogram(*incident, wave)
    residual = seismogram(*incident, wave)
    residual["dux"], residual["duy"] = map(float, outgoing - incident)
    # Encode the outgoing slowness directly for an independent zero-residual
    # calculation of the weight.  The P grid and S paths are unchanged.
    outgoing_reference = seismogram(*outgoing, wave)
    outgoing_reference.data = baseline.data
    ref = timed.migrate(outgoing_reference, parent, s, *args)
    wrong_center = timed.migrate(baseline, parent, s, *args)
    observed = timed.migrate(residual, parent, s, *args)
    assert all(trace.live for trace in (ref, wrong_center, observed))
    assert np.max(np.abs(np.asarray(ref.domega) - wrong_center.domega)) > 1e-6
    np.testing.assert_allclose(observed.domega, ref.domega, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(observed.migrated_data, wrong_center.migrated_data)
    # Legacy bottom-phase timing still uses the incident vector.
    legacy = migrate_one_seismogram(residual, parent, s, pg, *args)
    legacy_baseline = migrate_one_seismogram(baseline, parent, s, pg, *args)
    assert legacy.live and legacy_baseline.live
    legacy_ref = migrate_one_seismogram(outgoing_reference, parent, s, pg, *args)
    np.testing.assert_allclose(legacy.domega, legacy_ref.domega, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(legacy.migrated_data, legacy_baseline.migrated_data)
    image = migrate_component(
        beams(residual),
        parent,
        timed,
        slowness_matrix(np.broadcast_to(incident, (5, 5, 2))),
        *args,
    )
    assert image.elog.size() == 0
    np.testing.assert_allclose(
        [image.get_value(2, 2, k)[3] for k in range(image.n3)],
        np.asarray(ref.domega)[::-1],
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("dt", [0.45, 0.90])
def test_nearly_vertical_receiver_rotation_is_independent_of_ray_step(dt):
    # This test checks the surface rotation. A 760 km nearly vertical S
    # ray extends beneath the incident P ray lattice at this slowness.
    incident = np.array([0.0, 0.06])
    outgoing = np.array([1e-5, 0.0])
    parent, _, s, vp, vs, cfg, timed = ray_fixture(incident, outgoing, dt, depth=710.0)
    cfg["stack_only"] = True
    data = seismogram(*incident, np.ones(2501))
    data.data = dmatrix(np.tile([[1.0], [0.0], [0.0]], (1, 2501)))
    data["dux"], data["duy"] = map(float, outgoing - incident)
    _, _, long_s, _, _, long_cfg, long_clock = ray_fixture(incident, outgoing, dt)
    long_cfg["stack_only"] = True
    outside = long_clock.migrate(data, parent, long_s, GCLscalarfield3d(), vp, vs, long_cfg)
    assert not outside.live
    assert any("no containing cell" in row.message for row in outside.elog.get_error_log())
    out = timed.migrate(data, parent, s, GCLscalarfield3d(), vp, vs, cfg)
    assert out.live
    # An eastward horizontal displacement is radial for this S ray.  The
    # scattering rotation can exchange R and T for oblique P incidence.
    # Compare with a very slightly more inclined S ray above the old
    # first-step geographic-distance threshold at both sampled steps.
    outgoing_wider = np.array([2e-4, 0.0])
    other = ray_fixture(incident, outgoing_wider, dt, depth=710.0)
    parent, _, s, vp, vs, cfg, timed = other
    cfg["stack_only"] = True
    data["dux"], data["duy"] = map(float, outgoing_wider - incident)
    ref = timed.migrate(data, parent, s, GCLscalarfield3d(), vp, vs, cfg)
    assert ref.live
    np.testing.assert_allclose(
        np.asarray(out.migrated_data)[:, 0],
        np.asarray(ref.migrated_data)[:, 0],
        atol=5e-3,
    )


@pytest.mark.parametrize("bad", [0.25, np.inf])
def test_invalid_surface_slowness_rejects_corner_without_terminating_process(bad):
    incident = np.array([0.048, -0.025])
    parent, _, _, vp, vs, cfg, timed = ray_fixture(incident, incident)
    residual = seismogram(*incident, np.ones(2501))
    residual["dux"], residual["duy"] = 0.04, 0.0
    slow = np.broadcast_to(incident, (5, 5, 2)).copy()
    slow[0, 0, 0] = bad
    with pytest.raises(MsPASSError, match=r"surface slowness at \(0, 0\)") as exc:
        migrate_component(
            beams(residual),
            parent,
            timed,
            slowness_matrix(slow),
            GCLscalarfield3d(),
            vp,
            vs,
            cfg,
        )
    assert exc.value.severity == ErrorSeverity.Invalid


def test_vector_interpolation_recomputes_weights_for_each_source_grid():
    def field(x_width):
        geometry = GCLgrid3d(3, 3, 3, "grid", *LOCATION, -1.0, 0., 1., 1., 1., 1, 1)
        result = GCLvectorfield3d(geometry, 1)
        for i, j, k in np.ndindex(3, 3, 3):
            point = Cartesian_point()
            point.x1, point.x2, point.x3 = x_width * i, j, k
            result.set_coordinates(point, i, j, k)
            result.set_value(DoubleVector([float(i)]), i, j, k)
        result.compute_extents()
        return result

    first, second = field(1.0), field(2.0)
    target = first.ctog(1.4, 0.8, 0.9)
    assert first.get_value(target)[0] == pytest.approx(1.4, abs=1e-8)
    assert second.get_value(target)[0] == pytest.approx(0.7, abs=1e-8)
    assert first.get_value(target)[0] == pytest.approx(1.4, abs=1e-8)


@pytest.mark.parametrize("receiver_timed", [False, True])
@pytest.mark.parametrize("stack_only,smooth", [(True, 0), (False, 3)])
def test_migration_masks_unrecorded_lags(receiver_timed, stack_only, smooth):
    incident = np.array([0.048, -0.025])
    parent, pg, s, vp, vs, cfg, timed = ray_fixture(incident, incident)
    cfg["stack_only"] = stack_only
    cfg["weighting_function_smoother_length"] = smooth
    args = (GCLscalarfield3d(), vp, vs, cfg)

    def migrate(data):
        if receiver_timed:
            return timed.migrate(data, parent, s, *args)
        return migrate_one_seismogram(data, parent, s, pg, *args)

    # A long ramp reads out native lags without relying on an analytic ray
    # clock or on the migrated component's signed rotation.
    times = -2.0 + 0.05 * np.arange(2501)
    reference = migrate(seismogram(*incident, np.ones(len(times))))
    ramp = migrate(seismogram(*incident, times))
    assert reference.live and ramp.live
    amplitude = np.asarray(reference.migrated_data)
    lag = np.sum(np.asarray(ramp.migrated_data) * amplitude, axis=0)
    lag /= np.sum(amplitude**2, axis=0)

    start, end = np.sort(lag)[[len(lag) // 4, 3 * len(lag) // 4]]
    short = seismogram(*incident, np.ones(17))
    short.set_t0(start)
    short.set_dt((end - start) / 16)
    result = migrate(short)
    assert result.live
    support = (lag >= start - 1e-10) & (lag <= end + 1e-10)
    assert np.any(lag < start - 1e-10) and np.any(lag > end + 1e-10)
    endpoints = np.isclose(lag[:, None], [start, end], atol=1e-10, rtol=0)
    assert np.count_nonzero(endpoints) == 2
    for short_values, full_values in (
        (np.asarray(result.migrated_data), amplitude),
        (np.asarray(result.domega), np.asarray(reference.domega)),
        (np.asarray(result.dweight), np.asarray(reference.dweight)),
    ):
        np.testing.assert_array_equal(short_values[..., ~support], 0)
        np.testing.assert_allclose(
            short_values[..., support], full_values[..., support], rtol=1e-12, atol=1e-13
        )

    # A beam can retain a fixed nominal clock while some intervals have
    # no contributing station. Endpoints remain live; gap interpolation
    # and smoothed illumination remain exactly zero in the gap.
    first, last = start + 4 * short.dt, end - 4 * short.dt
    short["pwstack_support"] = f"{start:.17g} {first:.17g} {last:.17g} {end:.17g}"
    gapped = migrate(short)
    assert gapped.live
    covered = support & ((lag <= first + 1e-10) | (lag >= last - 1e-10))
    assert np.any(support & ~covered) and np.all(covered[endpoints.any(axis=1)])
    for values, original in (
        (np.asarray(gapped.migrated_data), amplitude),
        (np.asarray(gapped.domega), np.asarray(reference.domega)),
        (np.asarray(gapped.dweight), np.asarray(reference.dweight)),
    ):
        np.testing.assert_array_equal(values[..., ~covered], 0)
        np.testing.assert_allclose(
            values[..., covered], original[..., covered], rtol=1e-12, atol=1e-13
        )

    short["pwstack_support"] = f"{start:.17g} {end:.17g} {first:.17g} {last:.17g}"
    assert not migrate(short).live


def test_receiver_lookup_recovers_cell_along_continuously_supported_ray():
    # The fast lookup misses the containing cell near the end of this S ray.
    ux, uy = 0.04, 0.03
    parent, _, _, vp, vs, cfg = geometry_for_ray(ux, uy)
    x, y = np.indices((5, 5)) - 2
    incident = np.stack((ux + 0.004 * x, uy + 0.004 * y), axis=-1)
    delta = np.array([-0.02, 0.02])
    pg = incident_grid(parent, 5, vp, incident)
    timed = ReceiverTimedPGrid(pg, np.zeros((pg.n1, pg.n2)))
    sg = Build_GCLraygrid(parent, slowness_matrix(incident + delta), vs, 690.0, 260.0, 0.9)
    cfg["border_padding"] = 5
    cfg["stack_only"] = True
    beam = seismogram(ux, uy, np.ones(2501))
    beam["dux"], beam["duy"] = map(float, delta)
    image = timed.migrate(beam, parent, sg, GCLscalarfield3d(), vp, vs, cfg)
    errors = [entry.message for entry in image.elog.get_error_log()]
    assert image.live and not errors, errors
    assert np.asarray(image.domega).all()


def test_signed_kernel_sampling_uses_physical_lag_and_recorded_support():
    from pwmigpy.pwmig.sensitivity import RayKernel

    incident = [0.048, -0.025]
    parent, _, ray, vp, vs, cfg, timed = ray_fixture(incident, incident)
    t = -2.0 + 0.05 * np.arange(2501)

    def migrate(values, kernel=None, support=None):
        beam = seismogram(*incident, values)
        if kernel is not None:
            kernel.attach(beam)
        if support is not None:
            beam["pwstack_support"] = support
        result = timed.migrate(beam, parent, ray, GCLscalarfield3d(), vp, vs, cfg)
        assert result.live
        return np.asarray(result.migrated_data).copy(), np.asarray(result.domega).copy()

    ramp, weight = migrate(t)
    unit, _ = migrate(np.ones_like(t))
    # An asymmetric pulse distinguishes correlation from convolution.
    taps = np.array([0.5, -1.0, 0.25])
    delay = 0.225
    kernel = RayKernel(taps, 0.05, [-1, 900], delay)
    data, illum = migrate(t, kernel)
    power = taps @ taps
    response = taps.sum() * ramp + unit * (taps @ (delay + 0.05 * np.arange(-1, 2)))
    live = illum > 0
    assert live.any()
    np.testing.assert_allclose(data[:, live], response[:, live] / power, atol=1e-12)
    np.testing.assert_allclose(illum[live], power * weight[live], atol=1e-12)
    # A sign change and a null interval have the same effect in dense and
    # factored response tables, including the illumination used to stack.
    z, gain = [-1, 240, 315, 900], np.array([-2.0, 0, 0, 1.5])
    factored = migrate(t, RayKernel(taps, 0.05, z, delay, gain=gain))
    dense = migrate(t, RayKernel(gain[:, None] * taps, 0.05, z, delay))
    for actual, expected in zip(factored, dense):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert np.any(live & (factored[1] == 0))
    partial = RayKernel([taps, taps], 0.05, [-1, 900], [delay, delay])
    gapped, gate = migrate(t, partial, "-2 30 40 123")
    missing = live & (gate == 0)
    assert missing.any() and (gate > 0).any()
    np.testing.assert_array_equal(gapped[:, missing], 0)
    np.testing.assert_allclose(gapped[:, gate > 0], data[:, gate > 0], atol=1e-12)


def test_primary_ps_log_vs_sensitivity():
    from pwmigpy.pwmig.sensitivity import ps_log_vs_sensitivity

    # Independent centered differences of the elastic continuity equations
    # with log(Vs) steps of +/-1e-5 below a 3.5 g/cm^3 reference medium.
    np.testing.assert_allclose(
        ps_log_vs_sensitivity([0, 0.045, 0.092], 8.5, 4.65),
        [0, 0.42092964341, 0.84994977393],
        atol=1e-9,
        rtol=0,
    )
    with pytest.raises(ValueError):
        ps_log_vs_sensitivity(1 / 8.5, 8.5, 4.65)
