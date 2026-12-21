"""Frequency aggregation, physical signs and the native migration entry point."""

import numpy as np
import pytest

from mspasspy.ccore.seismic import Seismogram, SeismogramEnsemble
from pwmigpy.ccore.gclgrid import GCLscalarfield3d, GCLvectorfield3d, extract_data_array
from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid, migrate_component
from pwmigpy.pwmig.frequency import FrequencyStack, fit_band_weights, migrate_bands

from test_incident_slowness import geometry_for_ray, seismogram, slowness_matrix


def event(signed, weight, name, quadrature=None):
    return FrequencyStack.from_event(
        ("lo", "hi"),
        signed,
        weight,
        event_id=name,
        grid_id="same-grid",
        quadrature=quadrature,
    )


def test_weighted_power_and_coherence_preserve_sign():
    a = event([[2.0, 3.0, 0.0], [-2.0, 3.0, 0.0]], [1, 1, 0], "a")
    b = event([[-2.0, 6.0, 0.0], [-6.0, 0.0, 0.0]], [1, 2, 0], "b")
    merged = a.merge(b)
    values = merged.images()
    np.testing.assert_allclose(values.signed, [[0, 3, np.nan], [-4, 1, np.nan]])
    np.testing.assert_allclose(values.event_power, [[4, 9, np.nan], [20, 3, np.nan]])
    np.testing.assert_allclose(values.coherence, [[0, 1, np.nan], [0.8, 1 / 3, np.nan]])
    np.testing.assert_array_equal(values.event_count, [2, 2, 0])
    np.testing.assert_allclose(values.effective_event_count, [2, 1.8, np.nan])
    np.testing.assert_array_equal(a.weight, [1, 1, 0])
    with pytest.raises(ValueError, match="duplicate"):
        merged.merge(a)
    with pytest.raises(ValueError, match="unsupported"):
        event([[1, 2], [1, 0]], [1, 0], "c")


def test_quadrature_coherence_and_dask_reduction():
    distributed = pytest.importorskip("distributed")
    bag = pytest.importorskip("dask.bag")
    a = event([[1.0], [1.0]], [1], "a", [[0.0], [0.0]])
    b = event([[0.0], [-1.0]], [1], "b", [[1.0], [0.0]])
    with (
        distributed.LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
        ) as cluster,
        distributed.Client(cluster, timeout=20) as client,
    ):
        events = bag.from_sequence([a, b], partition_size=1)
        actual = events.fold(FrequencyStack.merge).compute(scheduler=client).images()
    np.testing.assert_array_equal(actual.signed, [[0.5], [0.0]])
    np.testing.assert_array_equal(actual.quadrature, [[0.5], [0.0]])
    np.testing.assert_array_equal(actual.event_power, [[1.0], [1.0]])
    np.testing.assert_array_equal(actual.coherence, [[0.5], [0.0]])


def test_frequency_native_radial_parity_and_clock_guard():
    ux, uy = 0.052, -0.012
    parent, p, grid, vp, vs, cfg = geometry_for_ray(ux, uy)
    x, y = np.indices((p.n1, p.n2)) - p.n1 // 2
    incident = ReceiverTimedPGrid(p, 85 * (ux * x + uy * y))
    slow = slowness_matrix(np.broadcast_to((ux, uy), (parent.n1, parent.n2, 2)))
    blank = GCLscalarfield3d()
    cfg["maximum_depth"], cfg["maximum_time_lag"], cfg["data_sample_interval"] = (
        760.0,
        130.0,
        0.225,
    )
    cfg["stack_only"] = True
    time = -2.0 + 0.05 * np.arange(2501)
    pulse = np.exp(-0.5 * ((time - 51.0) / 4.5) ** 2)
    # Opposite signed RF samples in bands produce opposite images under the
    # exact same residual, absolute P-relative clock and signed C++ kernel.
    components = {}
    for key, sign in (("positive", 1), ("negative", -1)):
        ens = SeismogramEnsemble()
        beam = seismogram(ux, uy, sign * pulse)
        beam["dux"], beam["duy"] = 0.014, -0.014
        ens.member.append(beam)
        ens.set_live()
        components[key] = [ens]
    geometry = (parent, incident, slow, blank, vp, vs, cfg, grid)
    originals = [Seismogram(value[0].member[0]) for value in components.values()]
    result = migrate_bands(components, *geometry, event_id="native", grid_id="fixture")
    direct = GCLvectorfield3d(grid, 5)
    direct.zero()
    direct += migrate_component(components["positive"][0], *geometry[:-1])
    fixed = extract_data_array(direct)
    weight = np.maximum(fixed[..., 3], 0)
    signed = np.where(weight > 0, fixed[..., 1], 0)
    assert np.any(abs(signed) > 0)
    np.testing.assert_array_equal(result.weight, weight)
    np.testing.assert_array_equal(result.numerator[0], signed)
    np.testing.assert_array_equal(result.numerator[1], -signed)
    for value, old in zip(components.values(), originals, strict=True):
        trace = value[0].member[0]
        assert (trace.t0, trace.dt, trace.npts) == (old.t0, old.dt, old.npts)
        np.testing.assert_array_equal(trace.data, old.data)
    components["negative"][0].member[0].t0 += 0.025
    with pytest.raises(ValueError, match="clocks"):
        migrate_bands(components, *geometry, event_id="bad", grid_id="fixture")


def test_band_fit_pairs_masks_and_profiles_scalar_gain():
    masks = np.array([[True, True], [True, False], [False, False]])
    a = np.array([[1.0, 0.0], [3.0, 1.0], [88.0, 2.0]])
    b = np.array([[4.0, 0.0], [2.0, 3.0], [2.0, 1.0]])
    w0 = np.array([[2.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    w1 = np.array([[1.0, 1.0], [4.0, 2.0], [2.0, 3.0]])

    def stack(base, band, weight, key):
        return FrequencyStack.from_event(
            ("baseline", "band"),
            np.stack([base, band]) * weight,
            weight,
            event_id=key,
            grid_id="wrapped-section",
        )

    for desired, optimum in ((0.4, 0.4), (1.5, 1.0)):
        # Both held directions predict the same coefficient after removing
        # separate offsets at each depth. The third node has no paired support.
        left = stack(a, a + (b - a) / desired + [4, 17], w0, "left")
        right = stack(b, b + (a - b) / desired + [-8, 33], w1, "right")
        fit = fit_band_weights(
            (left, right), "baseline", ["band"], mask=masks, center_axis=0
        )
        assert fit["gain"] == 1
        assert fit["weights"] == pytest.approx({"band": optimum})
        assert fit["baseline_weight"] == pytest.approx(1 - optimum, abs=1e-12)
        assert fit["training_loss_ratio"] == pytest.approx(
            (1 - optimum / desired) ** 2, abs=1e-12
        )
        assert [d["paired_samples"] for d in fit["diagnostics"]] == [3, 3]
        assert [d["baseline_sse"] for d in fit["diagnostics"]] == pytest.approx([9, 9])
    with pytest.raises(ValueError, match="disjoint"):
        fit_band_weights((left, left), "baseline", ["band"])

    # With identical band and baseline arms, gain alone is identifiable.
    left = stack(a, a, w0, "left")
    right = stack(2 * a, 2 * a, w1, "right")
    fit = fit_band_weights(
        (left, right), "baseline", ["band"], mask=masks, fit_gain=True
    )
    assert fit["gain"] == pytest.approx(0.8)
    assert fit["baseline_only_gain"] == pytest.approx(0.8)
    assert fit["training_loss_ratio"] == pytest.approx(0.9)
    assert fit["baseline_only_loss_ratio"] == pytest.approx(0.9)
    assert fit["baseline_weight"] + fit["weights"]["band"] == pytest.approx(1)
