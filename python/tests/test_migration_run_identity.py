"""Dataset restart and grid compatibility for production stacks."""

from types import SimpleNamespace

import numpy as np
import pytest
from mspasspy.ccore.utility import ErrorSeverity, MsPASSError

from pwmigpy.ccore.gclgrid import (
    GCLgrid3d,
    GCLvectorfield3d,
    PWMIGfielddata,
    load_numpy_data,
)
from pwmigpy.ccore.pwmigcore import PWMIGmigrated_seismogram
from pwmigpy.pwmig import dataset, gridstacker


class Documents:
    def __init__(self, documents):
        self.documents = documents

    def find(self, query, projection=None):
        for doc in self.documents:
            if all(doc.get(key) == value for key, value in query.items()):
                yield (
                    doc
                    if projection is None
                    else {key: doc[key] for key in projection if key in doc}
                )


def test_dataset_restart_filters_exact_run(monkeypatch, tmp_path):
    parameter_file = tmp_path / "pwmig.pf"
    parameter_file.write_text("use_residual_psf_weighting true\n")
    valid = {
        "name": "pwmigdata_done",
        "pwmig_base_fieldname": "pwmigdata",
        "pwstack_data_tag": "pwstack_data",
        "source_collection": "telecluster",
        "pwmig_weighting_mode": "residual_psf",
        "telecluster_id": "done",
    }
    wrong_runs = {
        "base": {"pwmig_base_fieldname": "earlier"},
        "tag": {"pwstack_data_tag": "earlier"},
        "mode": {"pwmig_weighting_mode": "matched"},
        "name": {"name": "unrelated_image"},
    }
    records = [
        {**valid, "name": f"pwmigdata_{sid}", "telecluster_id": sid, **change}
        for sid, change in wrong_runs.items()
    ]
    records.extend([valid, {"name": "pwmigdata_old", "telecluster_id": "old"}])
    db = SimpleNamespace(
        name="database",
        GCLfielddata=Documents(records),
        wf_Seismogram=Documents(
            [
                {"data_tag": "pwstack_data", "telecluster_id": sid}
                for sid in ("done", "old", *wrong_runs)
            ]
        ),
    )
    client = SimpleNamespace(get_database=lambda _: db, get_scheduler=lambda: None)
    monkeypatch.setattr(dataset, "migrate_event", lambda *_args, **_kwargs: object())
    writes = []
    monkeypatch.setattr(
        dataset, "GCLdbsave", lambda _, __, **kwargs: writes.append(kwargs)
    )
    dataset.pwmig_dataset(
        client, db.name, str(parameter_file), restart=True, initialize_workers=False
    )
    assert {write["auxdata"]["telecluster_id"] for write in writes} == {
        "old",
        *wrong_runs,
    }
    for write in writes:
        assert "dfile" not in write
        for key in ("pwmig_base_fieldname", "pwstack_data_tag", "pwmig_weighting_mode"):
            assert write["auxdata"][key] == valid[key]


def test_matched_support_requires_positive_solid_angle():
    field = np.ones((1, 1, 3, 6))
    field[0, 0, :, 3] = [0, -1, 0.1]
    image, denominator = gridstacker.normalize_by_solid_angle(field, 0)
    np.testing.assert_array_equal(denominator.mask.ravel(), [True, True, False])
    np.testing.assert_array_equal(image[0, 0, :, 0], [0, 0, 1])


def test_legacy_native_field_rejects_nonunit_weight():
    grid = GCLgrid3d(2, 2, 2, "grid", 0.2, 0.5, 6370.0, 0.0, 1.0, 1.0, 1.0, 0, 0)
    field = PWMIGfielddata(grid)
    with pytest.raises(
        MsPASSError, match="nonunit beam weights require a matched field"
    ) as error:
        field.accumulate(PWMIGmigrated_seismogram(), 0.5)
    assert error.value.severity == ErrorSeverity.Invalid


def test_gridstacker_rejects_incompatible_fields_before_stacking(monkeypatch):
    grid = GCLgrid3d(2, 2, 2, "grid", 0.2, 0.5, 6370.0, 0.0, 1.0, 1.0, 1.0, 0, 0)
    legacy = GCLvectorfield3d(grid, 5)
    data = np.ones((2, 2, 2, 5))
    data[0, :, :, :3] = 0
    load_numpy_data(legacy, data)
    matched = GCLvectorfield3d(grid, 6)
    shifted = GCLvectorfield3d(legacy)
    point = shifted.get_coordinates(1, 1, 1)
    point.x1 += 0.1
    shifted.set_coordinates(point, 1, 1, 1)
    control = SimpleNamespace(solid_angle_cutoff=0.1, clip_level=5)
    saves = []
    monkeypatch.setattr(gridstacker, "GCLdbread", lambda _, doc: doc["field"])
    monkeypatch.setattr(gridstacker, "save_results", lambda *_args: saves.append(True))

    def stack(fields, modes=None):
        inputs = [{"field": field} for field in fields]
        if modes:
            for doc, mode in zip(inputs, modes, strict=True):
                doc["pwmig_weighting_mode"] = mode
        gridstacker.gridstacker(inputs, None, control, methods=["average"])

    with pytest.raises(ValueError, match="component count"):
        stack([legacy, matched])
    with pytest.raises(ValueError, match="grid coordinates"):
        stack([legacy, shifted])
    with pytest.raises(ValueError, match="component count"):
        gridstacker.stack_data([data, np.zeros((2, 2, 2, 6))], 0.1, 5)
    with pytest.raises(ValueError, match="weighting modes"):
        stack([matched, GCLvectorfield3d(matched)], ["matched", "residual_psf"])
    assert not saves
    stack([legacy, GCLvectorfield3d(legacy)])
    assert saves == [True]


def test_gridstacker_pools_local_beam_weights_and_saves_mask(monkeypatch):
    grid = GCLgrid3d(2, 2, 2, "grid", 0.2, 0.5, 6370.0, 0.0, 1.0, 1.0, 1.0, 0, 0)
    fields = []
    for amplitude, weight in [(1.0, 1.0), (-3.0, 0.01)]:
        data = np.zeros((2, 2, 2, 6))
        data[..., 3] = 0.2
        data[..., 5] = weight
        data[0, 0, 0, :3] = np.array([1, -1, 2]) * amplitude * weight
        data[1, 0, 0, 3] = 0.05
        data[1, 0, 1, 2] = np.nan
        fields.append(load_numpy_data(GCLvectorfield3d(grid, 6), data))
    saved = {}
    monkeypatch.setattr(gridstacker, "GCLdbread", lambda _, doc: fields[doc["i"]])

    def save(_, field, **kwargs):
        saved[field.name] = gridstacker.extract_data_array(field).copy()

    monkeypatch.setattr(gridstacker, "GCLdbsave", save)
    control = SimpleNamespace(
        solid_angle_cutoff=0.1, clip_level=5, save_weight_data=True, dir="."
    )
    gridstacker.gridstacker(
        iter([{"i": 0}, {"i": 1}]), None, control, methods=["average", "illumination"]
    )
    np.testing.assert_allclose(saved["stack_average"][0, 0, 0], [-1, 1, -2])
    np.testing.assert_allclose(
        saved["stack_illumination"][0, 0, 0], np.array([1, -1, 2]) * 0.97 / 1.01
    )
    np.testing.assert_allclose(saved["stack_sumwt_illumination"][0], 1.01)
    np.testing.assert_array_equal(saved["stack_sumwt_illumination"][1, 0], [-1, -1])
    np.testing.assert_array_equal(saved["stack_illumination"][1, 0], 0)
