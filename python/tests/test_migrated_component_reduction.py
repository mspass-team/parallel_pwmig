"""Database-free regression for remapping worker and serial ray fields."""

import pickle

import numpy as np
import pytest
from distributed import Client, Future, LocalCluster
from mspasspy.ccore.utility import ErrorSeverity, MsPASSError

from pwmigpy.ccore.gclgrid import DoubleVector, GCLvectorfield3d
from pwmigpy.ccore.pwmigcore import Build_GCLraygrid
from pwmigpy.pwmig import pwmig
from test_incident_slowness import geometry_for_ray, slowness_matrix


@pytest.mark.parametrize("processes", [False, True])
def test_completed_and_saved_components_use_common_grid(tmp_path, processes):
    parent, _, output, _, vs, _ = geometry_for_ray(0.052, -0.012)
    folded = []
    for slow in ((0.052, -0.012), (-0.012, -0.052)):
        ray = Build_GCLraygrid(
            parent,
            slowness_matrix(np.broadcast_to(slow, (5, 5, 2))),
            vs,
            760.0,
            260.0,
            0.45,
        )
        field = GCLvectorfield3d(ray, 1)
        for i, j, k in np.ndindex(ray.n1, ray.n2, ray.n3):
            gp = ray.geo_coordinates(i, j, k)
            c = parent.gtoc(gp)
            field.set_value(DoubleVector([c.x1 + 2 * c.x2]), i, j, k)
        folded.append(field)
    out = GCLvectorfield3d(output, 1)
    out.zero()
    serial = GCLvectorfield3d(out)
    for field in folded:
        serial += field

    # Real Dask futures, one worker with a shared in-memory prototype.
    # Two scratch files ensure worker accumulation cannot reuse mutable state.
    paths = []
    for i, field in enumerate(folded):
        path = tmp_path / f"ray{i}.pkl"
        with path.open("wb") as out_file:
            pickle.dump(field, out_file)
        paths.append(path)
    with LocalCluster(
        protocol="tcp" if processes else "inproc",
        processes=processes,
        n_workers=1,
        threads_per_worker=2,
        dashboard_address=None,
    ) as cluster, Client(cluster) as client:
        tasks = client.scatter(folded, hash=False)
        memory = pwmig._sum_completed_components(client, GCLvectorfield3d(out), tasks)

        prototype = client.scatter(out, hash=False)
        saved = [
            client.submit(pwmig.sum_scratch_file_content, path, 1, prototype)
            for path in paths
        ]
        files = pwmig._sum_completed_components(client, GCLvectorfield3d(out), saved)
        assert client.gather(prototype).get_value(2, 2, out.n3 // 2)[0] == 0

        # A scratch file may carry earlier components. Replay must use the
        # submitted byte offsets, not take the first N objects in the file.
        stale = tmp_path / "stale.pkl"
        stale_field = GCLvectorfield3d(folded[0])
        stale_field.zero()
        assert pwmig.safe_append(stale, stale_field) == 0
        offsets = [pwmig.safe_append(stale, field) for field in folded]
        indexed = pwmig.sum_components_by_file(
            client, GCLvectorfield3d(out), [({}, stale, offset) for offset in offsets]
        )
    k = out.n3 // 2
    center = out.geo_coordinates(2, 2, k)
    position = parent.gtoc(center)
    expected = 2 * (position.x1 + 2 * position.x2)
    assert np.isclose(serial.get_value(2, 2, k)[0], expected, atol=0.002)
    assert list(memory.get_value(2, 2, k)) == list(serial.get_value(2, 2, k))
    assert list(files.get_value(2, 2, k)) == list(serial.get_value(2, 2, k))
    assert list(indexed.get_value(2, 2, k)) == list(serial.get_value(2, 2, k))
    assert out.get_value(2, 2, k)[0] == 0


@pytest.mark.parametrize("submit_window", [1, 2])
def test_migrate_event_routes_memory_and_disk_components(
    monkeypatch, tmp_path, submit_window
):
    from types import SimpleNamespace

    from mspasspy.ccore.seismic import SeismogramEnsemble
    from pwmigpy.ccore.gclgrid import GCLscalarfield3d
    from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid, migrate_component
    from test_incident_slowness import seismogram
    from pwmigpy.pwmig.sensitivity import RayKernel

    incident_u = [0.052, -0.012]
    parent, p, out_nodes, vp, vs, cfg = geometry_for_ray(*incident_u)
    incident = slowness_matrix(np.broadcast_to(incident_u, (5, 5, 2)))
    x, y = np.indices((p.n1, p.n2)) - p.n1 // 2
    boundary = ReceiverTimedPGrid(p, 85 * (incident_u[0] * x + incident_u[1] * y))
    cfg["stack_only"] = True
    cfg["maximum_depth"] = 760.0
    cfg["maximum_time_lag"] = 130.0
    cfg["data_sample_interval"] = 0.225
    cfg["Incident_TTgrid_zdecfac"] = 1
    cfg["source_collection"] = "source"
    cfg["accumulate"] = True
    cfg["stack_grid_name"] = "output"
    cfg["Parent_GCLgrid_Name"] = "parent"
    cfg["clear_scratch_data"] = True
    cfg["save_component_directory"] = str(tmp_path)
    cfg["sliding_window_size"] = submit_window

    beams = {}
    for i, du in enumerate(([-0.014, 0.014], [0.014, -0.014])):
        ens = SeismogramEnsemble()
        t = -2.0 + 0.05 * np.arange(2501)
        beam = seismogram(*incident_u, np.exp(-0.5 * ((t - 45) / 1.0) ** 2))
        beam["dux"], beam["duy"] = du
        ens.member.append(beam)
        ens.set_live()
        beams[i] = ens

    class Database:
        name = "fixture"

        def __init__(self):
            self.wf_Seismogram = SimpleNamespace(
                count_documents=lambda query: len(beams),
                find=lambda query: SimpleNamespace(
                    gridid=query.get("gridid"),
                    distinct=lambda _: list(beams),
                    close=lambda: None,
                ),
            )

        def __getitem__(self, collection):
            assert collection == "source"
            return SimpleNamespace(
                find_one=lambda query: dict(lat=3.0, lon=5.0, depth=100.0)
            )

        def read_data(self, cursor, collection):
            assert collection == "wf_Seismogram"
            return beams[cursor.gridid]

    class MsPASS:
        def __init__(self, scheduler):
            self.scheduler = scheduler

        def get_database(self, name):
            assert name == "fixture"
            return Database()

        def get_scheduler(self):
            return self.scheduler

    def set_dbclient(dask_worker):
        dask_worker.data["dbclient"] = MsPASS(None)

    def get_grid(_, name, object_type):
        return {"parent": parent, "output": out_nodes}[name]

    monkeypatch.setattr(pwmig, "GCLdbread_by_name", get_grid)
    monkeypatch.setattr(
        pwmig,
        "load_velocity_models",
        lambda *_: (vp, vs, GCLscalarfield3d(), GCLscalarfield3d()),
    )
    monkeypatch.setattr(pwmig, "BuildSlownessGrid", lambda *args, **kwargs: incident)
    monkeypatch.setattr(pwmig, "ComputeIncidentWaveRaygrid", lambda *_: p)
    monkeypatch.setattr(pwmig, "receiver_timed_p_grid", lambda *_: boundary)

    def run(client, parallel, save, aperture_stencil=None):
        cfg["parallel"] = parallel
        cfg["save_components"] = save
        return pwmig.migrate_event(
            MsPASS(client),
            "fixture",
            "event",
            cfg,
            "regular-image",
            minimum_data=0,
            verbose=True,
            receiver_timing=True,
            aperture_stencil=aperture_stencil,
            ray_kernel=(lambda beam: RayKernel([-2], beam.dt))
            if submit_window == 2 else None,
        )

    ref = GCLvectorfield3d(out_nodes, 5)
    ref.zero()
    for ensemble in beams.values():
        ref += migrate_component(
            ensemble, parent, boundary, incident, GCLscalarfield3d(), vp, vs, cfg
        )

    def center_column(image):
        return np.array([list(image.get_value(2, 2, k)) for k in range(image.n3)])

    assert np.max(np.abs(center_column(ref)[:, 1])) > 0.5
    serial = run(None, False, False)
    padding = cfg["border_padding"]
    cfg["border_padding"] = padding - 1
    with pytest.raises(MsPASSError, match="border padding") as failure:
        run(None, False, False)
    assert failure.value.severity == ErrorSeverity.Invalid
    cfg["border_padding"] = padding
    old_index = tmp_path / "event.index"
    old_index.write_bytes(pickle.dumps([({}, "old-component.migdata", 0)]))
    with LocalCluster(
        protocol="inproc",
        processes=False,
        n_workers=1,
        threads_per_worker=2,
        dashboard_address=None,
    ) as cluster, Client(cluster) as client:
        client.run(set_dbclient)
        submitted_queries = []
        unreleased = set()
        submit = client.submit
        release = Future.release

        def recording_submit(function, *args, **kwargs):
            future = submit(function, *args, **kwargs)
            if function is pwmig._migrate_component_parallel:
                submitted_queries.append(args[0])
                unreleased.add(future.key)
                assert len(unreleased) <= submit_window
            return future

        def recording_release(future):
            unreleased.discard(future.key)
            return release(future)

        with monkeypatch.context() as changes:
            changes.setattr(client, "submit", recording_submit)
            changes.setattr(Future, "release", recording_release)
            memory = run(client, True, False)
            assert not unreleased
            disk = run(client, True, True)
            assert not unreleased
        # A bad native result must surface in both Dask paths before it is
        # accumulated or written as a complete component.
        cfg["border_padding"] = padding - 1
        for save in (False, True):
            with pytest.raises(MsPASSError, match="border padding") as failure:
                run(client, True, save)
            assert failure.value.severity == ErrorSeverity.Invalid
        if submit_window == 2:
            from scipy.sparse import csr_matrix
            from pwmigpy.ccore.gclgrid import extract_data_array

            expected = {}

            def aperture(gridid, native_raygrid, output_image):
                ray = extract_data_array(native_raygrid).reshape(-1, 6)
                weight = gridid + 1
                expected[gridid] = weight * ray.sum(axis=0)
                rows = np.arange(len(ray))
                columns = np.zeros(len(ray), dtype=int)
                shape = (len(ray), output_image.n1 * output_image.n2 * output_image.n3)
                return csr_matrix((np.full(len(ray), weight), (rows, columns)), shape=shape)

            cfg["border_padding"] = padding
            with pytest.raises(ValueError, match="requires matched weighting"):
                run(None, False, False, aperture)
            cfg["use_matched_stack_normalization"] = True
            with pytest.raises(ValueError, match="requires in-memory accumulation"):
                run(None, True, True, aperture)
            try:
                projected_serial = run(None, False, False, aperture)
                assert set(expected) == set(beams)
                expected_value = sum(expected.values())
                assert np.any(expected_value[:3] < 0)
                assert expected_value[5] > 0
                from scipy.sparse import eye

                opts = dict(
                    mspass_client=MsPASS(None), dbname="fixture", sid="event",
                    pf=cfg, output_image_name="joint", minimum_data=0,
                    receiver_timing=True, aperture_stencil=aperture,
                    ray_kernel=lambda beam: RayKernel([-2], beam.dt),
                )
                size = out_nodes.n1 * out_nodes.n2
                joint = pwmig.migrate_directions(
                    [opts, opts], [eye(size), eye(size)], damping=1.0
                )
                np.testing.assert_allclose(joint["path"], 0.0, atol=1e-10)
                np.testing.assert_allclose(
                    joint["receiver"].flat[0], expected_value[1] / expected_value[5]
                )
                detail = dict(
                    aperture=[[1, 1]], profiles=[[1.], [-1.]], pre_p=[[0.], [0.]],
                    footprint=csr_matrix(([1.], ([0], [0])), shape=(size*out_nodes.n3, 2)),
                    gain=1., fraction=0.5,
                )
                enriched = pwmig.migrate_event(**opts, station_detail=detail)
                first = extract_data_array(enriched).reshape(-1, 6)[0]
                np.testing.assert_allclose(first[1], expected_value[1] + 0.5*expected_value[5])
                events = [dict(opts, sid=str(j), station_detail=detail) for j in range(3)]
                with pytest.raises(ValueError, match="event family"):
                    pwmig.migrate_directions(
                        events, detail_sectors=[0, 1, 2], detail_families=[0, 1, 0]
                    )
                directional = pwmig.migrate_directions(
                    events, detail_sectors=[0, 1, 2], detail_families=[0, 1, 2]
                )
                np.testing.assert_allclose(
                    directional["receiver"].flat[0], first[1] / first[5]
                )
                expected.clear()
                projected_dask = run(client, True, False, aperture)
                assert set(expected) == set(beams)
            finally:
                cfg["use_matched_stack_normalization"] = False
            for projected in (projected_serial, projected_dask):
                values = extract_data_array(projected).reshape(-1, 6)
                np.testing.assert_allclose(values[0], expected_value)
                assert np.count_nonzero(values[1:]) == 0

    # Inspect the original objects to detect mutable query reuse, even if
    # Dask serialized each argument before the next mutation.
    assert [query["gridid"] for query in submitted_queries] == [0, 1, 0, 1]
    expected = center_column(ref)
    if submit_window == 2:
        # The signed numerator and positive illumination travel independently.
        expected[:, :3] *= -2
        expected[:, 3] *= 4
        assert all(not e.member[0].is_defined("pwmig_ray_kernel") for e in beams.values())
    for image in (serial, memory, disk):
        assert image.name == "regular-image"
        np.testing.assert_allclose(center_column(image), expected, atol=1e-11)
    assert not old_index.exists()
    assert not list(tmp_path.iterdir())


def test_saved_invalid_component_rejects_partial_image(tmp_path):
    from pwmigpy.ccore.gclgrid import PWMIGfielddata

    _, _, grid, _, _, _ = geometry_for_ray(0.052, -0.012)
    component = PWMIGfielddata(grid)
    component.elog.log_error("native", "Path missing", ErrorSeverity.Invalid)
    filename = tmp_path / "historical.pkl"
    offset = pwmig.safe_append(filename, component)

    with pytest.raises(
        MsPASSError, match="historical.pkl, record 0.*invalid ray"
    ) as failure:
        pwmig.sum_scratch_file_content(
            filename, 1, GCLvectorfield3d(grid, 5), offsets=[offset]
        )
    assert "Path missing" in str(failure.value)


def test_accumulator_handles_empty_and_rejects_mismatched_components():
    _, _, geometry, _, _, _ = geometry_for_ray(0.052, -0.012)
    output = GCLvectorfield3d(geometry, 5)
    output.zero()
    output += GCLvectorfield3d()
    assert list(output.get_value(2, 2, output.n3 // 2)) == [0.0] * 5

    with pytest.raises(RuntimeError, match="different component counts"):
        output += GCLvectorfield3d(geometry, 1)


def test_curved_remap_uses_convex_weights_and_real_cell_support():
    from pwmigpy.ccore.gclgrid import Cartesian_point, GCLgrid3d

    def field(n1, coordinates):
        grid = GCLgrid3d(
            n1, 2, 2, "curved", 0.5, -1.0, 6370.0, 0.0, 1.0, 1.0, 1.0, 0, 0
        )
        for index in np.ndindex(n1, 2, 2):
            point = Cartesian_point()
            point.x1, point.x2, point.x3 = coordinates(*index)
            grid.set_coordinates(point, *index)
        grid.compute_extents()
        grid.set_lookup_origin(0, 0, 0)
        return GCLvectorfield3d(grid, 5)

    # At y=0.5 the true x sampling is [0, 1.25, 2.50]. The origin
    # Jacobian uses spacing 1 and can report the wrong neighboring cell.
    source = field(3, lambda i, j, k: (i * (1 + 0.5 * j), j, k))
    original = {}
    for i, j, k in np.ndindex(3, 2, 2):
        value = [0.0, -float(i), 0.0, [1.01, 0.01, 2.01][i], 1.0]
        source.set_value(DoubleVector(value), i, j, k)
        original[i, j, k] = value
    x = [1.10, 1.249, 1.251, 2.51]
    stack = field(4, lambda i, j, k: (x[i], 0.5 + 0.01 * j, 0.5 + 0.01 * k))
    stack.zero()
    stack += source
    # Known trilinear inverse u=x/1.25 along this slice. The signed
    # numerator and positive illumination must use identical weights.
    u = np.asarray(x[:-1]) / 1.25
    expected = np.stack(
        [
            np.zeros(3),
            -u,
            np.zeros(3),
            np.interp(u, [0, 1, 2], [1.01, 0.01, 2.01]),
            np.ones(3),
        ],
        axis=1,
    )
    np.testing.assert_allclose(
        [list(stack.get_value(i, 0, 0)) for i in range(3)], expected, atol=1.0e-13
    )
    assert list(stack.get_value(3, 0, 0)) == [0.0] * 5
    for index, value in original.items():
        assert list(source.get_value(*index)) == value
