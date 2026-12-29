"""Exact dense and distributed small-tile checks for the station Kirchhoff pair."""

import pickle

import numpy as np
import pytest
from dask import compute, delayed
from mspasspy.ccore.seismic import Seismogram, SeismogramEnsemble, TimeReferenceType
from scipy.signal import hilbert

from pwmigpy.pwmig.kirchhoff import (
    PsKirchhoff,
    fit_ps_plane,
    migrate_ps,
    stack_ps_sectors,
)


def _dense(coordinates, gain, wavelets, npts):
    nobs, nvox = coordinates.shape
    matrix = np.zeros((nobs, npts, nvox))
    for i, wavelet in enumerate(wavelets):
        wavelet = np.asarray(wavelet)
        radius = len(wavelet) // 2
        for j, center in enumerate(coordinates[i]):
            if not gain[i, j] or not radius <= center <= npts - 1 - radius:
                continue
            lower = int(np.floor(center))
            fraction = center - lower
            for sample, scale in ((lower, 1 - fraction), (lower + 1, fraction)):
                if scale:
                    support = slice(sample - radius, sample + radius + 1)
                    matrix[i, support, j] += scale * gain[i, j] * wavelet
    return matrix.reshape(nobs * npts, nvox)


def test_paired_asymmetric_and_derivative_wavelets_match_explicit_matrix():
    shape, npts, dt = (2, 2, 2), 9, 0.07
    t0 = np.array([-2.05, 0.43])
    coordinate = np.array(
        [
            [1, 2.25, 6.75, 7, 7.25, 0.9, 3.25, np.nan],
            [7, 6.5, 5.4, 1, -0.5, 2.7, np.nan, 1.5],
        ]
    )
    gain = np.array([[1, -2, 0.5, -4, 3, 1, 0.2, 0], [1, -1, 2, 0.4, 0.8, -0.7, 0, 3]])
    wavelet = [[0.7, -1.5, 0.3], [0.25, -1, 0, 1, -0.25]]
    lag = (t0[:, None] + dt * coordinate).reshape((2, *shape))
    operator = PsKirchhoff(lag, gain.reshape(lag.shape), wavelet, dt, t0, npts)
    matrix = _dense(coordinate, gain, wavelet, npts)
    model = (np.arange(8).reshape(shape) - 3) / 4
    data = np.sin(np.arange(18)).reshape((2, 9))
    precision = [0.25, 2.5]
    weight = np.repeat(precision, npts)

    synthetic = operator.forward(model)
    adjoint = operator.adjoint(data)
    np.testing.assert_allclose(synthetic.ravel(), matrix @ model.ravel(), atol=2e-14)
    np.testing.assert_allclose(adjoint.ravel(), matrix.T @ data.ravel(), atol=2e-14)
    assert np.vdot(synthetic, data) == pytest.approx(np.vdot(model, adjoint), abs=2e-14)
    gradient, illumination = operator.migrate(data, precision)
    expected_normal = (matrix.T * weight) @ matrix
    np.testing.assert_allclose(
        gradient.ravel(), matrix.T @ (weight * data.ravel()), atol=2e-14
    )
    np.testing.assert_allclose(
        illumination.ravel(), expected_normal.diagonal(), atol=2e-14
    )
    for j in (0, 3, 6):  # Include endpoint and an off-grid fractional PSF.
        point = np.eye(8)[j].reshape(shape)
        np.testing.assert_allclose(
            operator.normal(point, precision).ravel(), expected_normal[:, j], atol=2e-14
        )
    linear = operator.aslinearoperator(precision)
    np.testing.assert_allclose(
        linear @ model.ravel(), np.sqrt(weight) * synthetic.ravel(), atol=2e-14
    )
    np.testing.assert_allclose(
        linear.rmatvec(data.ravel()),
        matrix.T @ (np.sqrt(weight) * data.ravel()),
        atol=2e-14,
    )


def test_single_tap_endpoint_no_wrap_and_duplicate_trace_reduction():
    lag = np.array([0, 3, 2.5, 3.1]).reshape((1, 1, 1, 4))
    ray = PsKirchhoff(lag, np.ones_like(lag), [2], 1, 0, 4)
    model = np.array([1, -2, 3, 4]).reshape(ray.grid_shape)
    expected = np.array([[2, 0, 3, -1]])
    np.testing.assert_array_equal(ray.forward(model), expected)
    np.testing.assert_array_equal(ray.illumination().ravel(), [4, 4, 2, 0])
    doubled = PsKirchhoff(
        np.repeat(lag, 2, axis=0), np.ones((2, 1, 1, 4)), [2], 1, 0, 4
    )
    gradient, illumination = compute(
        delayed(pickle.loads)(pickle.dumps(doubled)).migrate(
            np.repeat(expected, 2, axis=0)
        ),
        scheduler="threads",
        num_workers=1,
    )[0]
    reference = ray.migrate(expected)
    np.testing.assert_array_equal(gradient, 2 * reference[0])
    np.testing.assert_array_equal(illumination, 2 * reference[1])
    omitted = doubled.migrate(np.vstack((expected, [[np.nan] * 4])), [2, 0])
    np.testing.assert_array_equal(omitted[0], gradient)
    np.testing.assert_array_equal(omitted[1], illumination)


def test_ensemble_adapter_uses_actual_clock_and_signed_component_order():
    ensemble = SeismogramEnsemble()
    for station, start, sign in (("A", -0.2, 1.0), ("B", 0.4, -1.0)):
        trace = Seismogram(6)
        trace["sta"] = station
        trace.dt, trace.t0, trace.tref = 0.2, start, TimeReferenceType.Relative
        np.asarray(trace.data)[1, :] = sign * np.arange(6)
        trace.set_live()
        ensemble.member.append(trace)
    ensemble.set_live()
    lags = np.array([0, 1]).reshape((2, 1, 1, 1))
    op, data = PsKirchhoff.from_ensemble(
        ensemble,
        lags,
        [1],
        gain=[2, -3],
        observation_ids=["A", "B"],
    )
    np.testing.assert_array_equal(op.t0, [-0.2, 0.4])
    np.testing.assert_array_equal(data, [np.arange(6), -np.arange(6)])
    np.testing.assert_array_equal(
        op.forward([[[1]]]), [[0, 2, 0, 0, 0, 0], [0, 0, 0, -3, 0, 0]]
    )
    with pytest.raises(ValueError, match="geometry IDs and order"):
        PsKirchhoff.from_ensemble(ensemble, lags, [1], observation_ids=["B", "A"])
    ensemble.member[1].dt = 0.3
    with pytest.raises(ValueError, match="share dt and npts"):
        PsKirchhoff.from_ensemble(ensemble, lags, [1])


def test_nonfinite_geometry_and_unsupported_wavelet_support():
    lags = np.array([np.nan, 0, 4]).reshape((1, 1, 1, 3))
    with pytest.raises(ValueError, match="nonzero gain requires"):
        PsKirchhoff(lags, np.ones_like(lags), [1, -1, 2], 1, 0, 5)
    operator = PsKirchhoff(
        lags, np.array([0, 2, -2]).reshape(lags.shape), [1, -1, 2], 1, 0, 5
    )
    assert not operator.forward(np.ones(operator.grid_shape)).any()
    assert not operator.illumination().any()
    with pytest.raises(ValueError, match="nonnegative"):
        operator.illumination([-1])


def test_signed_plane_response_and_joint_migration():
    from pwmigpy.pwmig.kirchhoff import FresnelBasis
    from pwmigpy.pwmig.ps_scattering import layered_ps_geometry, ps_boundary_wavelet
    from pwmigpy.pwmig.sensitivity import ps_log_vs_sensitivity

    # The stationary phase of a 3-D boundary must cancel the derivative phase.
    vp, vs, p, z, dt = 9.7, 5.1, 0.055, 610.23, 0.1
    qs, qp = (np.sqrt(v**-2 - p**2) for v in (vs, vp))
    x = np.arange(-750.0, 751.0, 10.0)
    xy = np.stack(np.meshgrid(x - z * p / qs, x, indexing="ij"), axis=-1)
    lag, gain = layered_ps_geometry(
        [[0, 0]], xy, [z], [p, 0], [0], [vp], [vs], cell_area_km2=100.0
    )

    def ricker(time):
        v = (np.pi * 0.125 * time) ** 2
        return (1 - 2 * v) * np.exp(-v)

    kernel = ps_boundary_wavelet(ricker(dt * np.arange(-140, 141)), dt)
    op = PsKirchhoff(lag, gain, kernel, dt, 0.0, 1900)
    model = np.ones(op.grid_shape)
    data = op.forward(model)
    clock = dt * np.arange(op.npts) - z * (qs - qp)
    near = abs(clock) < 5
    expected = ps_log_vs_sensitivity(p, vp, vs) * ricker(clock[near])
    np.testing.assert_allclose(data[0, near], expected, atol=0.025)
    basis = FresnelBasis(xy.shape[:2], 10, [z], vs, 0.125)
    np.testing.assert_allclose(basis(model), model, atol=1e-12)
    batch = (op, data, None)
    result = migrate_ps([batch, batch], basis=basis, iterations=2, damping=0.1)
    np.testing.assert_allclose(result["gradient"], 2 * op.adjoint(data))
    np.testing.assert_allclose(result["projected"], basis(result["gradient"]))
    assert np.linalg.norm(op.forward(result["image"]) - data) < np.linalg.norm(data)


def test_sector_stack_uses_local_projected_support():
    def basis(tile):
        projected = tile.copy()
        projected[:2] = tile[:2].mean(axis=0)
        return projected

    illuminations = ([8, 0, 4, 0], [0, 2, 1e-14, 0], [0, 0, 0, 0])
    sectors = (
        {"gradient": 2.5 * support, "illumination": support}
        for support in (
            np.array(x, dtype=float).reshape(4, 1, 1) for x in illuminations
        )
    )
    result = stack_ps_sectors(sectors, basis)
    np.testing.assert_array_equal(result["image"].ravel(), [2.5, 2.5, 2.5, 0])
    np.testing.assert_array_equal(result["weight"].ravel(), [3, 3, 2, 0])
    np.testing.assert_array_equal(result["sector_count"].ravel(), [2, 2, 1, 0])


def test_migrate_ps_quadrature_matches_padded_analytic_trace():
    lags = np.array([[0.5, 3.0], [1.0, 2.5], [0, 1]]).reshape(3, 1, 1, 2)
    op = PsKirchhoff(lags, np.ones_like(lags), [1, -2, 3], 1, 0, 5)
    data = np.array([[1, 2, -4, 0, 5], [2, -2, 0, 1, -3], [np.nan] * 5])
    precision = [0.5, 2, 0]
    batches = [(op, data, precision)] * 2

    def basis(tile):
        return 2 * tile

    baseline = migrate_ps(batches, basis=basis)
    result = migrate_ps(batches, basis=basis, quadrature=True)
    for key, value in baseline.items():
        np.testing.assert_array_equal(result[key], value)
    reference = hilbert(data[:2], N=2 * op.npts).imag[:, : op.npts]
    expected = op.migrate(np.vstack((reference, data[2])), precision)[0]
    np.testing.assert_allclose(result["quadrature"], 2 * expected)


def test_sector_stack_quadrature_support_coherence_and_polarity():
    keys = ("gradient", "quadrature", "illumination")
    rows = [
        [[3, 0, 0, 1], [-4, 3, 0, 2], [4, 9, 1, 0]],
        [[-3, 0, 0, 1], [4, 0, 0, 2], [1, 0, 0, 0]],
    ]
    sectors = [dict(zip(keys, row)) for row in np.array(rows).reshape(2, 3, 4, 1, 1)]

    def stack(sectors):
        return stack_ps_sectors(iter(sectors), lambda tile: tile)

    result = stack(sectors)
    plain = [
        {k: v for k, v in sector.items() if k != "quadrature"} for sector in sectors
    ]
    for key, value in stack(plain).items():
        np.testing.assert_array_equal(result[key], value)
    expected = {
        "score": [-1.5 / np.sqrt(2), 0, 0, 0],
        "phase_coherence": [1 / 3, 1, 0, 0],
        "phase_weighted": [-0.5 / np.sqrt(2), 0, 0, 0],
        "effective_sectors": [9 / 5, 1, 1, 0],
    }
    for key, values in expected.items():
        np.testing.assert_allclose(result[key].ravel(), values)
    for invalid in (
        {},
        {"quadrature": np.full((4, 1, 1), np.nan)},
        {"quadrature": [0]},
    ):
        with pytest.raises(ValueError, match="quadrature"):
            stack([sectors[0], dict(plain[1], **invalid)])


def test_fit_ps_plane_matches_dense_svd_with_replaced_wavelets():
    lag = np.array([[1, 6.5, 3], [2.5, 7, 4], [4, 2, 6], [2, 3, 7]], dtype=float)
    lag = lag.reshape(2, 2, 1, 3)
    gain = np.broadcast_to([2, -1, 1e-4], lag.shape)
    initial = PsKirchhoff(lag, gain, [[1, 0, 0], [0, 1, 0, 0, 0]], 1, 0, 10)
    op = initial.with_wavelet([[2, -1, 1], [1, 0, -2, 1, 0]])
    assert op._rows is initial._rows
    with pytest.raises(ValueError, match="support"):
        initial.with_wavelet([1, 2, 3])
    horizontal = np.broadcast_to(np.eye(3)[:, None, None, :], (3, *op.grid_shape))
    design = np.stack([op.forward(model)[0] for model in horizontal], axis=1)
    trace = np.sin(np.arange(10))
    data = np.vstack((trace, np.full_like(trace, np.nan)))
    expected, _, rank, _ = np.linalg.lstsq(2 * design, 2 * trace, rcond=0.01)
    result = fit_ps_plane([(op, data, [1, 0]), (op, data, [3, 0])])
    np.testing.assert_allclose(result["profile"], expected, atol=1e-12)
    assert result["rank"] == rank == 2


def test_finite_aperture_plane_leakage_preserves_the_signed_residual():
    from pwmigpy.pwmig.kirchhoff import separate_ps_plane

    weight = np.array([1.0, 2.0, 0.0])[:, None, None]
    stack = dict(weight=weight, sector_count=(weight > 0))
    plane = dict(stack, image=weight**2)
    data = dict(stack, image=plane["image"] - weight)
    result = separate_ps_plane(data, plane)
    np.testing.assert_allclose(result["scattered"], -weight)
    np.testing.assert_allclose(result["balanced"].ravel(), [2.4, 1.4, 0])
    with pytest.raises(ValueError, match="paired"):
        separate_ps_plane(data, dict(plane, weight=weight * 2))
