import numpy as np
import pytest
from dask import delayed
from scipy.sparse import csr_matrix

from pwmigpy.pwmig.kernel_migration import (
    kernel_terms,
    solve_kernel_update,
    spatial_prediction_score,
)


def add_terms(left, right):
    return left.merge(right)


def test_signed_migration_matches_eliminated_linear_model():
    rng = np.random.default_rng(84)
    h = rng.normal(size=(12, 5))
    v = rng.normal(size=(12, 3))
    h[:, -1] = 0.0
    y = rng.normal(size=12)
    noise = rng.uniform(0.8, 1.3, len(y))
    precision = np.linalg.inv(np.diag(noise**2) + v @ v.T)
    terms = []
    for s in [slice(0, 6), slice(6, None)]:
        terms.append(
            delayed(kernel_terms)(
                csr_matrix(h[s]), y[s], noise[s], model_id="fixed-model", volume=v[s]
            )
        )
    reduced = delayed(add_terms)(*terms)
    serial = reduced.compute(scheduler="synchronous").image()
    parallel = reduced.compute(scheduler="processes", num_workers=2).image()
    np.testing.assert_allclose(serial.gradient, h.T @ precision @ y)
    np.testing.assert_allclose(serial.illumination, np.diag(h.T @ precision @ h))
    np.testing.assert_array_equal(parallel.gradient, serial.gradient)
    np.testing.assert_array_equal(parallel.step, serial.step)
    assert np.isnan(serial.step[-1])
    dx = rng.normal(size=h.shape[1])

    def objective(m):
        residual = y - h @ m
        return 0.5 * residual @ precision @ residual

    eps = 1.0e-4
    np.testing.assert_allclose(
        (objective(eps * dx) - objective(-eps * dx)) / (2 * eps),
        -serial.gradient @ dx,
        rtol=1.0e-9,
    )


def test_no_volume_retains_polarity_and_checks_basis():
    h = np.array([[1.0, 0], [-1.0, 0]])
    positive = kernel_terms(h, [1, -1], [1, 1], model_id="shared")
    negative = kernel_terms(h, [-1, 1], [1, 1], model_id="other")
    np.testing.assert_equal(positive.image().step, [1.0, np.nan])
    np.testing.assert_equal(negative.image().step, [-1.0, np.nan])
    with pytest.raises(ValueError, match="basis"):
        positive.merge(negative)


@pytest.mark.parametrize("with_volume", [False, True])
def test_kernel_update_matches_dense_joint_fit(with_volume):
    rng = np.random.default_rng(48)
    boundary = rng.normal(size=(23, 5))
    boundary[:, -1] = 0.8 * boundary[:, 0]
    volume = rng.normal(size=(23, 2)) if with_volume else np.empty((23, 0))
    residual = rng.normal(size=23)
    noise = rng.uniform(0.5, 1.5, size=23)
    damping = 0.42
    joint = np.column_stack((boundary, volume)) / noise[:, None]
    precision = np.diag(np.r_[np.full(5, damping**2), np.ones(volume.shape[1])])
    expected = np.linalg.solve(
        joint.T @ joint + precision, joint.T @ (residual / noise)
    )

    update = solve_kernel_update(
        csr_matrix(boundary),
        residual,
        noise,
        damping=damping,
        volume=volume if with_volume else None,
        atol=1e-12,
        btol=1e-12,
    )
    np.testing.assert_allclose(
        np.r_[update.boundary, update.volume], expected, atol=1e-11
    )
    np.testing.assert_allclose(
        update.data_residual_norm, np.linalg.norm(joint @ expected - residual / noise)
    )
    assert update.normal_residual_norm < 1e-10
    with pytest.raises(RuntimeError, match="LSQR failed"):
        solve_kernel_update(boundary, residual, noise, damping=damping, maxiter=1)


def test_spatial_prediction_score_independent_clusters():
    rng = np.random.default_rng(785)
    observed, predicted = rng.normal(size=(2, 5, 2, 3))
    noise = np.arange(1, 6)[:, None, None]
    blocks = [40, 20, 40, 10, 20]

    def whiten_center(values):
        mean = np.average(values, axis=0, weights=noise[:, 0, 0] ** -2.0)
        return (values - mean) / noise

    obs, pred = map(whiten_center, (observed, predicted))
    norm = np.sum(obs**2, axis=(1, 2))
    improvement = norm - np.sum((obs - pred) ** 2, axis=(1, 2))
    expected_gain = improvement.sum() / norm.sum()
    clusters = np.stack([np.asarray(blocks) == label for label in (10, 20, 40)])
    expected_spread = (
        np.sqrt(1.5)
        * np.linalg.norm(clusters @ (improvement - expected_gain * norm))
        / norm.sum()
    )
    score = spatial_prediction_score(
        observed + 100, predicted - 30, blocks, noise_std=noise
    )
    np.testing.assert_allclose(score, (expected_gain, expected_spread), atol=1e-13)
    nearly_constant = np.ones((5, 3))
    nearly_constant[0] += np.finfo(float).eps
    assert spatial_prediction_score(nearly_constant, predicted[:, 0], blocks) == (0, 0)
    with pytest.raises(ValueError, match="two geographic clusters"):
        spatial_prediction_score(observed, predicted, np.zeros(5, dtype=int))
