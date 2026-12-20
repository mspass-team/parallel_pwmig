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
    # For coincident horizontal slownesses, P is more inclined than S.
    # With the downward S tangent, the native specular frame points its
    # radial component against the supplied horizontal propagation vector.
    # Test sign consistency at both depths as well as polarity linearity.
    peak = int(np.argmax(np.abs(positive[1])))
    assert positive[1, peak] < -0.85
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
