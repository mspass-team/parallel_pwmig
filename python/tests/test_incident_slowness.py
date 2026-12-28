"""Database-free synthetic regressions for incident-wave migration."""

import numpy as np
import pytest

from mspasspy.ccore.seismic import Seismogram, SlownessVector, TimeReferenceType
from mspasspy.ccore.utility import Metadata, dmatrix
from pwmigpy.ccore.gclgrid import GCLgrid, GCLscalarfield3d
from pwmigpy.ccore.pwmigcore import (
    Build_GCLraygrid,
    ComputeIncidentWaveRaygrid,
    SlownessVectorMatrix,
    migrate_one_seismogram,
)
from pwmigpy.ccore.seispp import DoubleVector, VelocityModel_1d


EARTH_RADIUS_KM = 6378.17
LOCATION = (np.deg2rad(39), np.deg2rad(-109))
VELOCITY_DEPTHS = np.array([0, 24, 220, 410, 660], dtype=float)
P_SPEED = np.array([6.2, 7.8, 8.25, 8.95, 10.1])
S_SPEED = np.array([3.6, 4.35, 4.55, 4.8, 5.55])


def model(velocity):
    velocity = np.asarray(velocity, dtype=float)
    result = VelocityModel_1d()
    result.nlayers = len(velocity)
    result.z = DoubleVector(VELOCITY_DEPTHS.tolist())
    result.v = DoubleVector(velocity.tolist())
    result.grad = DoubleVector([0.0] * len(velocity))
    return result


def slowness_matrix(vectors):
    result = SlownessVectorMatrix(*vectors.shape[:2])
    for i, j in np.ndindex(vectors.shape[:2]):
        result.set_slowness(SlownessVector(*vectors[i, j]), i, j)
    return result


def grid(shape, azimuth=0.0):
    return GCLgrid(
        *shape,
        "synthetic",
        *LOCATION,
        -1.0,
        azimuth,
        85.0,
        85.0,
        shape[0] // 2,
        shape[1] // 2,
    )


def incident_grid(parent, padding, velocity, vectors, max_depth=920.0):
    return ComputeIncidentWaveRaygrid(
        parent,
        padding,
        GCLscalarfield3d(),
        velocity,
        slowness_matrix(vectors),
        max_depth,
        260.0,
        0.45,
        1,
        False,
    )


def distances_from_surface(rays, i, j):
    indexes = range(rays.n3 - 1, -1, -1)
    coords = np.array([(rays.lat(i, j, k), rays.lon(i, j, k)) for k in indexes])
    dlat, dlon = (coords - coords[0]).T
    hav = np.sin(dlat / 2) ** 2 + np.cos(coords[0, 0]) * np.cos(coords[:, 0]) * (
        np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(hav))


def test_incident_grid_matches_explicitly_extended_slowness_model():
    shape = (3, 5)
    pad = 2
    vectors = np.empty((*shape, 2))
    for i, j in np.ndindex(shape):
        vectors[i, j] = [0.035 + 0.003 * i, -0.014 + 0.005 * j]
    velocity = model(np.full(5, 8.0))
    padded = incident_grid(grid(shape), pad, velocity, vectors)
    # Independent reference constructs the extended matrix explicitly and
    # uses the non-incident ray builder, which needs no internal padding.
    explicit = np.pad(vectors, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    direct = Build_GCLraygrid(
        grid(explicit.shape[:2]),
        slowness_matrix(explicit),
        velocity,
        920.0,
        260.0,
        0.45,
    )
    assert padded.n3 == direct.n3
    for i, j in np.ndindex(explicit.shape[:2]):
        p_offset = distances_from_surface(padded, i, j)
        direct_offset = distances_from_surface(direct, i, j)
        # Cover both interior and padding, including corners and edges.
        np.testing.assert_allclose(p_offset, direct_offset, atol=1e-6)
        assert p_offset[-1] > 100
        for coordinate in ("lat", "lon"):
            padded_position = getattr(padded, coordinate)
            direct_position = getattr(direct, coordinate)
            np.testing.assert_allclose(
                [padded_position(i, j, k) for k in range(padded.n3)],
                [direct_position(i, j, k) for k in range(direct.n3)],
                atol=1e-10,
                rtol=0.0,
            )
        np.testing.assert_allclose(
            [padded.depth(i, j, k) for k in range(padded.n3)],
            [direct.depth(i, j, k) for k in range(direct.n3)],
            atol=1e-7,
        )
    k = direct.n3 // 2
    assert padded.get_value(pad, pad, k) == pytest.approx(
        direct.get_value(pad, pad, 0) - direct.get_value(pad, pad, k)
    )


def spherical_differential_time(depth, horizontal_slowness):
    """Integrate qS-qP with independent spherical radial ray geometry."""
    p = horizontal_slowness * EARTH_RADIUS_KM
    dt = 0.025
    z = np.arange(dt / 2, depth, dt)
    layer = np.searchsorted(VELOCITY_DEPTHS, z, side="right") - 1
    radius = EARTH_RADIUS_KM - z

    def q(velocities):
        return np.sqrt(1.0 / velocities[layer] ** 2 - (p / radius) ** 2)

    return dt * np.sum(q(S_SPEED) - q(P_SPEED))


def geometry_for_ray(ux, uy):
    parent = grid((5, 5))
    vectors = np.broadcast_to([ux, uy], (5, 5, 2)).copy()
    vp, vs = model(P_SPEED), model(S_SPEED)
    pad = 4
    p = incident_grid(parent, pad, vp, vectors)
    s = Build_GCLraygrid(parent, slowness_matrix(vectors), vs, 760.0, 260.0, 0.45)
    cfg = Metadata()
    for key, value in dict(
        use_3d_velocity_model=False,
        use_grt_weights=True,
        stack_only=False,
        border_padding=pad,
        depth_padding_multiplier=1.21,
        taper_length_turning_rays=2.0,
        recompute_weight_functions=True,
        weighting_function_smoother_length=0,
        slowness_grid_deltau=0.014,
        ray_trace_depth_increment=2.0,
    ).items():
        cfg[key] = value
    # Avoid entering the legacy partial-lookup path if geometric assumptions
    # change. Use exactly the surface-to-bottom S coordinates of the test.
    for k in range(s.n3):
        assert np.isfinite(p.get_value(s.geo_coordinates(2, 2, k)))
    return parent, p, s, vp, vs, cfg


def seismogram(ux, uy, samples):
    dt, t0 = 0.05, -2.0
    out = Seismogram(len(samples))
    out.set_dt(dt)
    out.set_t0(t0)
    out.tref = TimeReferenceType.Relative
    out.set_live()
    for key, value in dict(
        ux0=ux, uy0=uy, ux=ux, uy=uy, ix1=2, ix2=2, gridid=4
    ).items():
        out[key] = value
    u = np.hypot(ux, uy)
    data = np.outer([ux / u, uy / u, 0.0], samples)
    out.data = dmatrix(data)
    return out


@pytest.mark.parametrize("magnitude,azimuth_deg", [(0.042, 24), (0.063, 121)])
@pytest.mark.parametrize("depth", [410.0, 660.0])
def test_oblique_plane_wave_impulse_recovers_spherical_conversion(
    depth, magnitude, azimuth_deg
):
    az = np.deg2rad(azimuth_deg)
    ux, uy = magnitude * np.sin(az), magnitude * np.cos(az)
    parent, p, s, vp, vs, cfg = geometry_for_ray(ux, uy)
    blank = GCLscalarfield3d()
    time = -2.0 + 0.05 * np.arange(2501)
    delay = spherical_differential_time(depth, magnitude)
    samples = np.exp(-0.5 * ((time - delay) / 0.45) ** 2)
    traces = [
        migrate_one_seismogram(
            seismogram(ux, uy, sign * samples), parent, s, p, blank, vp, vs, cfg
        )
        for sign in (1, -1)
    ]
    assert all(d.live and d.elog.size() == 0 for d in traces)
    positive, negative = (np.array(d.migrated_data) for d in traces)
    np.testing.assert_allclose(positive, -negative, atol=1e-12)
    depths = np.array([s.depth(2, 2, k) for k in range(s.n3 - 1, -1, -1)])
    # For coincident horizontal slownesses the upgoing P ray is more
    # inclined than the upgoing S ray.  Positive ENZ radial displacement
    # projects positively onto the scattering R direction.
    peak = int(np.argmax(np.abs(positive[1])))
    assert positive[1, peak] > 0.85
    assert abs(positive[0, peak]) < 0.08
    # Allow finite ray-depth sampling and the first-order P time correction.
    assert depths[peak] == pytest.approx(depth, abs=4.0)


def test_migration_rejects_incomplete_incident_path_with_diagnostic():
    ux, uy = 0.052, -0.012
    parent, _, s, vp, vs, cfg = geometry_for_ray(ux, uy)
    vectors = np.broadcast_to([ux, uy], (5, 5, 2)).copy()
    shallow_p = incident_grid(parent, 4, vp, vectors, max_depth=260.0)
    # The first samples have a valid P travel-time lookup. The P grid ends
    # before the last S sample, so this exercises partial coverage.
    assert np.isfinite(shallow_p.get_value(s.geo_coordinates(2, 2, s.n3 - 1)))
    assert shallow_p.depth(6, 6, 0) < s.depth(2, 2, 0) - 100.0
    data = seismogram(ux, uy, np.ones(2501))
    output = migrate_one_seismogram(
        data, parent, s, shallow_p, GCLscalarfield3d(), vp, vs, cfg
    )
    assert not output.live
    assert any(
        "P travel-time grid lookup failed at ray index" in entry.message
        for entry in output.elog.get_error_log()
    )


def test_receiver_timed_curved_front_and_worker_transfer():
    """Use a separately traced grid and integrate the imposed surface gradient."""
    import pickle

    from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid

    ux, uy = 0.052, -0.012
    parent, _, s, vp, vs, cfg = geometry_for_ray(ux, uy)
    a, b = np.indices((5, 5)) - 2
    vectors = np.stack((ux + 0.004 * a, uy + 0.002 * b), axis=-1)
    p = incident_grid(parent, 4, vp, vectors)
    # The slowness builder extends the nearest edge into the padding.
    # Integrate that piecewise-linear gradient in grid coordinates.
    x, y = np.indices((13, 13)) - 6

    def primitive(u):
        return 0.5 * u**2 - 0.5 * np.maximum(abs(u) - 2, 0) ** 2

    times = 85 * (ux * x + uy * y + 0.004 * primitive(x) + 0.002 * primitive(y))
    explicit = np.pad(vectors, ((4, 4), (4, 4), (0, 0)), mode="edge")
    reference = Build_GCLraygrid(
        grid((13, 13)), slowness_matrix(explicit), vp, 920.0, 260.0, 0.45
    )
    # The independent builder yields elapsed time from the surface.
    for i, j, k in np.ndindex(reference.n1, reference.n2, reference.n3):
        elapsed = reference.get_value(i, j, k)
        reference.set_value(times[i, j] - elapsed, i, j, k)

    original = p.get_value(3, 7, p.n3 - 1)
    timed = ReceiverTimedPGrid(p, times)
    shifted = ReceiverTimedPGrid(p, times + 800.0)
    restored = pickle.loads(pickle.dumps(timed))
    assert p.get_value(3, 7, p.n3 - 1) == original
    depths = np.array([s.depth(2, 2, k) for k in range(s.n3)])
    args = GCLscalarfield3d(), vp, vs, cfg
    for target in (410.0, 660.0):
        k = int(np.argmin(abs(depths - target)))
        lag = s.get_value(2, 2, k) + reference.get_value(s.geo_coordinates(2, 2, k))
        lag -= times[6, 6]
        time = -2.0 + 0.05 * np.arange(2501)
        data = seismogram(ux, uy, np.exp(-0.5 * ((time - lag) / 0.2) ** 2))
        traces = []
        for boundary in (timed, shifted, restored):
            result = boundary.migrate(data, parent, s, *args)
            assert result.live and result.elog.size() == 0
            traces.append(np.array(result.migrated_data))
            amplitude = np.linalg.norm(traces[-1], axis=0)
            assert amplitude.max() > 0.8
            assert np.argmax(amplitude) == s.n3 - 1 - k
        np.testing.assert_allclose(traces[0], traces[1], atol=1e-10)
        np.testing.assert_allclose(traces[0], traces[2], atol=1e-10)


def test_receiver_timing_rejects_bad_boundary_or_padding():
    from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid

    ux, uy = 0.052, -0.012
    parent, p, s, vp, vs, cfg = geometry_for_ray(ux, uy)
    times = np.zeros((p.n1, p.n2))
    with pytest.raises(ValueError):
        ReceiverTimedPGrid(GCLscalarfield3d(), [])
    for bad in (times[:-1], times[:, :-1], times + np.nan, times + np.inf):
        with pytest.raises(ValueError):
            ReceiverTimedPGrid(p, bad)
    cfg["border_padding"] = 3
    result = ReceiverTimedPGrid(p, times).migrate(
        seismogram(ux, uy, np.ones(2501)), parent, s, GCLscalarfield3d(), vp, vs, cfg
    )
    assert not result.live and result.elog.size() > 0


def test_timed_component_matches_single_ray_after_transport():
    from distributed.protocol import deserialize, serialize
    from mspasspy.ccore.seismic import SeismogramEnsemble
    from pwmigpy.ccore.gclgrid import PWMIGfielddata
    from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid, migrate_component

    ux, uy = 0.052, -0.012
    parent, p, s, vp, vs, cfg = geometry_for_ray(ux, uy)
    cfg["maximum_depth"] = 760.0
    cfg["maximum_time_lag"] = 130.0
    cfg["data_sample_interval"] = 0.225
    svm = slowness_matrix(np.broadcast_to([ux, uy], (5, 5, 2)))
    x, y = np.indices((p.n1, p.n2)) - 6
    boundary = ReceiverTimedPGrid(p, 85 * (ux * x + uy * y))
    wave = np.exp(-0.5 * ((np.arange(2501) * 0.05 - 48) / 1.5) ** 2)
    ensemble = SeismogramEnsemble(1)
    ensemble.member.append(seismogram(ux, uy, wave))
    ensemble.set_live()
    args = GCLscalarfield3d(), vp, vs, cfg
    for incident in (p, boundary):
        transported = deserialize(*serialize(incident, on_error="raise"))
        image = migrate_component(ensemble, parent, transported, svm, *args)
        if incident is p:
            trace = migrate_one_seismogram(ensemble.member[0], parent, s, p, *args)
        else:
            trace = boundary.migrate(ensemble.member[0], parent, s, *args)
        assert trace.live and not trace.elog.size()
        expected = PWMIGfielddata(s)
        expected.accumulate(trace)
        assert image.elog.size() == 0 and image.n3 == s.n3
        data = np.array([list(image.get_value(2, 2, k)) for k in range(image.n3)])
        ref = np.array([list(expected.get_value(2, 2, k)) for k in range(s.n3)])
        assert np.max(np.abs(ref[:, :3])) > 0
        np.testing.assert_allclose(data, ref, rtol=1e-10, atol=1e-14)


def test_direct_p_boundary_requires_a_direct_arrival(monkeypatch):
    import pwmigpy.pwmig.pwmig as driver

    class EmptyModel:
        def __init__(self, model):
            assert model == "iasp91"

        def get_travel_times(self, **kwargs):
            assert kwargs["phase_list"] == ["P", "Pdiff"]
            return []

    monkeypatch.setattr(driver, "TauPyModel", EmptyModel)
    parent, p, *_ = geometry_for_ray(0.052, -0.012)
    with pytest.raises(ValueError, match="padded node"):
        driver.receiver_timed_p_grid(p, -10, -75, 30)
    with pytest.raises(RuntimeError, match="travel time calculator failed"):
        driver.BuildSlownessGrid(parent, -10, -75, 30, phase=["P", "Pdiff"])


def test_scalar_interpolation_does_not_reuse_weights_from_another_event():
    _, p, s, *_ = geometry_for_ray(0.052, -0.012)
    _, q, *_ = geometry_for_ray(0.025, 0.035)
    point = s.geo_coordinates(2, 2, 130)
    other = s.geo_coordinates(2, 2, 125)
    # Give both grids the same varying index values but different ray paths.
    for field in (p, q):
        for i, j, k in np.ndindex(field.n1, field.n2, field.n3):
            field.set_value(i + 0.2 * j + 0.05 * k, i, j, k)
    first = p.get_value(point)
    second = q.get_value(point)
    q.get_value(other)
    assert q.get_value(point) == pytest.approx(second, abs=1e-12)
    assert p.get_value(point) == pytest.approx(first, abs=1e-12)


@pytest.mark.parametrize("element", ["svp", "sh", "vertical-svp"])
@pytest.mark.parametrize("jump", [0.06, -0.06])
def test_dipping_interface_residual_beam_geometry(monkeypatch, element, jump):
    from mspasspy.ccore.seismic import SeismogramEnsemble
    from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid, migrate_component

    vp, vs, h = 8.0, 4.5, 410.0
    z = np.arange(0.0, 1501.0, 2.0)
    radius = EARTH_RADIUS_KM
    monkeypatch.setitem(globals(), "VELOCITY_DEPTHS", z)
    monkeypatch.setitem(globals(), "P_SPEED", vp * (1 - z / radius))
    monkeypatch.setitem(globals(), "S_SPEED", vs * (1 - z / radius))
    az = np.deg2rad(37.0)
    p = 0.06 * np.array([np.sin(az), np.cos(az)])
    s = np.zeros(2) if element == "vertical-svp" else p + [0.014, -0.014]
    qp = np.sqrt(vp**-2 - p @ p)
    qs = np.sqrt(vs**-2 - s @ s)
    kp, ks = np.r_[p, qp], np.r_[s, qs]
    # Tangential slowness continuity sets the upward interface normal.
    # These plane wave gradients refer to an Earth-flattened halfspace.
    normal = ks - kp
    tangent = np.cross(kp, ks)
    tangent /= np.linalg.norm(tangent)
    radial = np.cross(ks * vs, tangent)
    wave_direction = tangent if element == "sh" else radial
    desired = 0 if element == "sh" else 1
    # At the central receiver the P/S lag follows directly from common
    # phase on the plane at (0,0,-flat_depth). The S ray intersects that
    # plane off center and generally samples a different physical depth.
    flat_depth = -radius * np.log1p(-h / radius)
    lag = (qs - qp) * flat_depth
    hit_z = flat_depth / (1 + normal[:2] @ s / (qs * normal[2]))
    hit_h = -radius * np.expm1(-hit_z / radius)
    parent, pg, _, vp_model, vs_model, cfg = geometry_for_ray(*p)
    cfg["maximum_depth"] = 760.0
    cfg["maximum_time_lag"] = 130.0
    cfg["data_sample_interval"] = 0.225
    cfg["stack_only"] = True
    x, y = np.indices((pg.n1, pg.n2)) - pg.n1 // 2
    boundary = ReceiverTimedPGrid(pg, 85 * (p[0] * x + p[1] * y))
    time = -2 + 0.05 * np.arange(2501)
    # Signed incident-wave test vectors. The transverse arm probes the
    # rotation independently; isotropic planar P incidence alone makes no SH.
    pulse = np.sign(jump) * np.exp(-0.5 * ((time - lag) / 0.8) ** 2)
    beam = seismogram(*p, pulse)
    beam.data = dmatrix(np.outer(wave_direction, pulse))
    beam["dux"], beam["duy"] = map(float, s - p)
    ensemble = SeismogramEnsemble(1)
    ensemble.member.append(beam)
    ensemble.set_live()
    conversion = migrate_component(
        ensemble,
        parent,
        boundary,
        slowness_matrix(np.broadcast_to(p, (5, 5, 2))),
        GCLscalarfield3d(),
        vp_model,
        vs_model,
        cfg,
    )
    assert conversion.elog.size() == 0
    values = np.asarray(
        [list(conversion.get_value(2, 2, k)) for k in range(conversion.n3)]
    )
    k = int(np.argmax(np.abs(values[:, desired])))
    assert values[k, desired] * np.sign(jump) > 0.95
    np.testing.assert_allclose(np.delete(values[k, :3], desired), 0, atol=0.06)
    assert conversion.depth(2, 2, k) == pytest.approx(hit_h, abs=2.5)


def test_vector_field_sum_remaps_different_rays_with_same_dimensions():
    from pwmigpy.ccore.gclgrid import DoubleVector as FieldVector, GCLvectorfield3d

    ux, uy = 0.052, -0.012
    parent, _, a, _, vs, _ = geometry_for_ray(ux, uy)
    b = Build_GCLraygrid(
        parent,
        slowness_matrix(np.broadcast_to([uy, -ux], (5, 5, 2))),
        vs,
        760.0,
        260.0,
        0.45,
    )
    assert a.n3 == b.n3
    left, right = GCLvectorfield3d(a, 1), GCLvectorfield3d(b, 1)
    left.zero()
    for i, j, k in np.ndindex(b.n1, b.n2, b.n3):
        gp = b.geo_coordinates(i, j, k)
        point = parent.gtoc(gp)
        right.set_value(FieldVector([point.x1 + 2 * point.x2]), i, j, k)
    center = (2, 2, a.n3 // 2)
    point = parent.gtoc(a.geo_coordinates(*center))
    left += right
    assert left.get_value(*center)[0] == pytest.approx(
        point.x1 + 2 * point.x2,
        abs=0.002,
    )


def test_solid_angle_migration_with_grt_weights_disabled():
    ux, uy = 0.052, -0.012
    parent, p, s, vp, vs, cfg = geometry_for_ray(ux, uy)
    cfg["use_grt_weights"] = False
    data = seismogram(ux, uy, np.ones(2501))
    result = migrate_one_seismogram(
        data, parent, s, p, GCLscalarfield3d(), vp, vs, cfg
    )
    assert result.live
    assert np.any(np.asarray(result.domega) > 0.0)
    np.testing.assert_array_equal(result.dweight, np.ones(s.n3))


def test_solid_angle_is_stable_at_datum_to_roundoff():
    from pwmigpy.ccore.gclgrid import r0_ellipse
    from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid

    ux, uy = 0.052, -0.012
    _, _, _, vp, vs, cfg = geometry_for_ray(ux, uy)
    parent = GCLgrid(5, 5, "datum", 0.0, 0.0, -1.0, 0.0, 85.0, 85.0, 2, 2)
    vectors = np.broadcast_to([ux, uy], (5, 5, 2)).copy()
    p = incident_grid(parent, 4, vp, vectors)
    s = Build_GCLraygrid(parent, slowness_matrix(vectors), vs, 760.0, 260.0, 0.45)
    receiver = ReceiverTimedPGrid(p, np.zeros((13, 13)))
    datum = r0_ellipse(0.0)
    last = s.n3 - 1
    data = seismogram(ux, uy, np.ones(2501))
    weights = []
    for offset in (0.0, -1.0e-12, 1.0e-12):
        s.set_coordinates(s.gtoc(0.0, 0.0, datum - offset), 2, 2, last)
        assert np.sign(s.depth(2, 2, last)) == np.sign(offset)
        result = receiver.migrate(data, parent, s, GCLscalarfield3d(), vp, vs, cfg)
        assert result.live
        # The top node also exercises the incident grid interpolation boundary.
        weights.append(np.asarray(result.domega)[1:])
    assert np.any(weights[0] > 0.0)
    np.testing.assert_allclose(weights[1], weights[0], atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose(weights[2], weights[0], atol=1e-12, rtol=1e-9)


def test_traced_component_preserves_vertical_migration_and_masks_node():
    from mspasspy.ccore.seismic import SeismogramEnsemble
    from mspasspy.ccore.utility import MsPASSError
    from pwmigpy.ccore.gclgrid import extract_data_array
    from pwmigpy.ccore.pwmigcore import (
        ReceiverTimedPGrid,
        migrate_component,
        migrate_component_traced,
    )
    from pwmigpy.pwmig.pwmig import _native_migrate_component
    from pwmigpy.pwmig.raytrace import ShearModes, pack_traced_geometry
    from pwmigpy.pwmig.sensitivity import RayKernel

    shape = (5, 5)
    parent = grid(shape)
    vectors = np.zeros((*shape, 2))
    slow = slowness_matrix(vectors)
    vp, vs = (model(np.full(5, speed)) for speed in (8., 4.5))
    pgrid = incident_grid(parent, 4, vp, vectors, max_depth=810.)
    timed = ReceiverTimedPGrid(pgrid, np.zeros((pgrid.n1, pgrid.n2)))
    rays = Build_GCLraygrid(parent, slow, vs, 700., 240., .45)
    cfg = geometry_for_ray(.045, 0.)[-1]
    cfg["maximum_depth"] = 700.
    cfg["maximum_time_lag"] = 120.
    cfg["data_sample_interval"] = .225
    cfg["stack_only"] = True
    lag_clock = -2. + .05 * np.arange(2501)
    beam = seismogram(1., 0., np.exp(-.5 * ((lag_clock - 45.) / 1.6) ** 2))
    for key in ("ux", "uy", "ux0", "uy0"):
        beam[key] = 0.
    ensemble = SeismogramEnsemble(1)
    ensemble.member.append(beam)
    ensemble.set_live()
    args = (parent, timed, slow, GCLscalarfield3d(), vp, vs, cfg)

    xyz = np.empty((*shape, rays.n3, 3))
    depth = np.empty(xyz.shape[:-1])
    for i, j, k in np.ndindex(depth.shape):
        idx = (i, j, rays.n3 - 1 - k)
        point = rays.geo_coordinates(*idx)
        pos = rays.gtoc(point.lat, point.lon, point.r)
        xyz[i, j, k] = (pos.x1, pos.x2, pos.x3)
        depth[i, j, k] = rays.depth(*idx)
    up = xyz[:, :, :1] - xyz[:, :, -1:]
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    up = np.broadcast_to(up, xyz.shape)
    lag = depth * (1. / 4.5 - 1. / 8.)
    support = np.ones_like(lag, dtype=bool)

    def traced_field(modes=None):
        return pack_traced_geometry(
            rays, xyz, lag, up / 8., up / 4.5, np.ones_like(lag), support,
            shear_modes=modes,
        )

    reference = migrate_component(ensemble, *args)
    actual = migrate_component_traced(ensemble, *args, traced_field())
    assert actual.elog.size() == reference.elog.size() == 0
    data = np.asarray(extract_data_array(actual))
    np.testing.assert_allclose(data, extract_data_array(reference), atol=2e-9, rtol=0)
    amplitude = np.linalg.norm(data[2, 2, :, :3], axis=-1)
    peak = int(np.argmax(amplitude))
    assert amplitude[peak] > 0.

    # A single linearly polarized shear arrival must survive even when
    # it lies entirely outside the nominal radial plane.
    cfg["transverse_guard_km"] = 85.0
    cfg["preserve_polarized_shear"] = True
    for direction in ([1., 0., 0.], [0., 1., 0.], [0.6, 0.8, 0.]):
        records = SeismogramEnsemble(ensemble)
        records.member[0].data = dmatrix(np.outer(direction, np.cos(lag_clock)))
        protected = migrate_component_traced(records, *args, traced_field())
        v = extract_data_array(protected)[2, 2]
        np.testing.assert_allclose(v[:, 5], v[:, 3] * v[:, 4], atol=1e-12)
    cfg["transverse_guard_km"] = 0.0
    cfg["preserve_polarized_shear"] = False

    # An east pulse splits equally onto two shear axes at 45 degrees.
    # Compare signed output, including the off-axis cancellation, at the
    # same physical node as the unsplit reference.
    axes = np.array([[1., 1., 0.], [1., -1., 0.]]) / np.sqrt(2.)
    distance = depth[2, 2, rays.n3 - 1 - peak] - depth[2, 2, 0]
    offsets = np.array([-1.5, 1.5])
    speeds = np.broadcast_to(1. / (1. / 4.5 + offsets / distance), (*lag.shape, 2))
    split = SeismogramEnsemble(ensemble)
    pulses = np.exp(-0.5 * ((lag_clock - 45. - offsets[:, None]) / 1.6) ** 2)
    split.member[0].data = dmatrix(axes.T @ (axes[:, :1] * pulses))
    modes = ShearModes(speeds, axes)

    def at_peak(records, field, pulse):
        result = _native_migrate_component(
            records, *args, ray_kernel=pulse, traced_geometry=field
        )
        return extract_data_array(result)[2, 2, peak, :3].copy()

    for pulse in (None, RayKernel([-.25, -1., .25], beam.dt)):
        target = at_peak(ensemble, traced_field(), pulse)
        raw = at_peak(split, traced_field(), pulse)
        assert np.linalg.norm(raw) < 0.75 * np.linalg.norm(target)
        np.testing.assert_allclose(
            at_peak(split, traced_field(modes), pulse), target, rtol=1e-9, atol=1e-10
        )

    support[2, 2, rays.n3 - 1 - peak] = False
    masked = migrate_component_traced(ensemble, *args, traced_field())
    np.testing.assert_array_equal(extract_data_array(masked)[2, 2, peak], 0.)

    cfg["transport_s_polarization"] = True
    transported = np.asarray(extract_data_array(
        migrate_component_traced(ensemble, *args, traced_field())
    ))
    np.testing.assert_array_equal(transported[2, 2, peak], 0.)
    np.testing.assert_allclose(
        np.linalg.norm(transported[..., :3], axis=-1),
        np.linalg.norm(np.asarray(extract_data_array(masked))[..., :3], axis=-1),
        rtol=1e-12,
        atol=1e-14,
    )
    with pytest.raises(MsPASSError, match="requires a traced S path"):
        migrate_component(ensemble, *args)
    cfg["transport_s_polarization"] = False

    cfg["ps_phase_gradient"] = True
    grt_off = migrate_component_traced(ensemble, *args, traced_field())
    np.testing.assert_array_equal(extract_data_array(grt_off), extract_data_array(masked))
    cfg["stack_only"] = False
    corrected = migrate_component_traced(ensemble, *args, traced_field())
    np.testing.assert_array_equal(extract_data_array(corrected)[2, 2, peak], 0.)
    support[:] = True
    corrected = migrate_component_traced(ensemble, *args, traced_field())
    analytic_weight = (1.0 / 4.5 - 1.0 / 8.0) ** 3 / (8.0 * np.pi**2)
    assert extract_data_array(corrected)[2, 2, peak, 4] == pytest.approx(analytic_weight)
    ordinary = migrate_component(ensemble, *args)
    assert extract_data_array(ordinary)[2, 2, peak, 4] == pytest.approx(analytic_weight)
    cfg["ps_phase_gradient"] = False
    cfg["stack_only"] = True
    response = [-0.25, -1.0, 0.25]
    kernel = RayKernel(response, beam.dt)
    explicit = _native_migrate_component(
        ensemble, *args, ray_kernel=kernel, traced_geometry=traced_field()
    )
    assert not ensemble.member[0].is_defined("pwmig_ray_kernel")
    kernel.attach(ensemble.member[0])
    standard = migrate_component(ensemble, *args)
    standard_data = np.asarray(extract_data_array(standard))
    assert np.vdot(data[2, 2, :, :3], standard_data[2, 2, :, :3]) < 0
    np.testing.assert_allclose(
        extract_data_array(explicit), standard_data, atol=2e-9, rtol=0
    )

    RayKernel(response, beam.dt, depths_km=[0, 700], delay_s=[0., -.05]).attach(
        ensemble.member[0]
    )
    with pytest.raises(MsPASSError, match="require zero ray kernel delay"):
        migrate_component_traced(ensemble, *args, traced_field())
