import numpy as np
import pytest
from dask import compute, delayed

from pwmigpy.pwmig.adjoint_migration import (
    RFModelField,
    adjoint_terms,
    horizontal_grid_map,
    solve_adjoint_update,
)


def test_matrix_free_joint_step_matches_explicit_common_prior():
    rng = np.random.default_rng(345)
    # Last boundary coordinate is inactive. Nonuniform physical scales
    # distinguish the chain rule from simply rescaling the final answer.
    dh = np.array([8.0, 20.0, 1.0])
    dv = np.array([0.01, 0.02, 0.04])
    mask = np.array([True, True, False])
    jac = rng.normal(size=(12, 6))
    residual = rng.normal(size=12)
    offset = np.array([2.0, 9.0, 1.0, 0.01, 0.002, 0.015])
    precision = 0.7

    def term(block):
        rows = slice(6 * block, 6 * (block + 1))
        loss_gradient = -jac[rows].T @ residual[rows]
        return adjoint_terms(
            loss_gradient[:3],
            loss_gradient[3:].reshape(1, 3),
            model_id="same grid",
            observation_id=str(block),
            depth_mask=mask,
        )

    one, two = compute(
        delayed(term)(0),
        delayed(term)(1),
        scheduler="processes",
        num_workers=2,
    )
    terms = one.merge(two)
    serial = term(0).merge(term(1))
    np.testing.assert_array_equal(terms.rhs.depth, serial.rhs.depth)
    np.testing.assert_array_equal(terms.rhs.volume, serial.rhs.volume)

    def data_normal(field):
        x = np.concatenate([field.depth, field.volume.ravel()])
        y = jac.T @ (jac @ x)
        return RFModelField(y[:3], y[3:].reshape(1, 3))

    step = solve_adjoint_update(
        terms,
        data_normal,
        depth_scale=dh,
        volume_scale=dv,
        prior_precision=precision,
        reference_offset=RFModelField(offset[:3], offset[3:].reshape(1, 3)),
        rtol=1e-11,
    )
    active = np.r_[mask, np.ones(3, dtype=bool)]
    scales = np.r_[dh, dv][active]
    design = jac[:, active] * scales
    expected = scales * np.linalg.solve(
        design.T @ design + precision * np.eye(len(scales)),
        design.T @ residual - precision * offset[active] / scales,
    )
    np.testing.assert_allclose(np.r_[step.depth, step.volume.ravel()][active], expected)
    assert step.depth[2] == 0
    with pytest.raises(ValueError, match="duplicate"):
        terms.merge(one)
    with pytest.raises(ValueError, match="common model"):
        terms.merge(
            adjoint_terms(
                np.zeros(3),
                np.zeros((1, 3)),
                model_id="different grid",
                observation_id="2",
            )
        )


def test_horizontal_map_affine_field_taper_and_transpose():
    east, north = np.array([-2, 0, 3]), np.array([-3, -1, 2, 4])
    xy = np.array([[[1, 1], [3, 4]], [[-2, -3], [3.01, 1]]])
    taper = np.array([[0.5, 1], [0, 1]])
    operator = horizontal_grid_map(east, north, xy, taper=taper)
    affine = (3 * east[None, :] - 2 * north[:, None] + 5).ravel()
    np.testing.assert_allclose(operator @ affine, [3, 6, 0, 0])
    rng = np.random.default_rng(35)
    x, y = rng.normal(size=operator.shape[1]), rng.normal(size=operator.shape[0])
    np.testing.assert_allclose(np.dot(operator @ x, y), np.dot(x, operator.T @ y))


@pytest.mark.parametrize("diagonal", [[1.0], [1.0, 2.0]])
def test_adjoint_update_checks_residual_at_operator_budget(diagonal):
    terms = adjoint_terms(
        np.full(len(diagonal), -2.0),
        np.zeros((1, 3)),
        model_id="fixed",
        observation_id="one",
        volume_mask=np.zeros((1, 3), dtype=bool),
    )
    calls = 0

    def data_normal(x):
        nonlocal calls
        calls += 1
        return RFModelField(x.depth * diagonal, x.volume)

    def solve():
        return solve_adjoint_update(
            terms, data_normal, depth_scale=1.0, volume_scale=1.0, maxiter=1
        )

    if len(diagonal) == 1:
        np.testing.assert_array_equal(solve().depth, [1.0])
    else:
        with pytest.raises(RuntimeError, match="did not converge"):
            solve()
    assert calls == 1
