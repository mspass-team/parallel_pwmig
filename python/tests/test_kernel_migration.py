import numpy as np
import pytest
from dask import delayed
from scipy.sparse import csr_matrix

from pwmigpy.pwmig.kernel_migration import kernel_terms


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
