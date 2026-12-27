"""Independent spherical Ps timing perturbation checks."""

import numpy as np
import pytest

from pwmigpy.pwmig.ps_timing import spherical_ps_delay


def test_vertical_ray_matches_travel_time_derivative_and_masks_turning():
    edges = np.array([0.0, 40.0, 100.0, 180.0])
    vp = np.array([7.0, 8.0, 9.0])
    vs = np.array([4.0, 4.5, 5.0])
    rates = {"P": 0.024, "S": -0.035}
    location = {"P": [], "S": []}

    def perturb(phase, depth, lat, lon):
        location[phase].extend(zip(lat, lon))
        return rates[phase]

    correction, valid = spherical_ps_delay(
        [28.0, 45.0],
        [-100.0, -90.0],
        [[0.0, 0.0], [0.3, 0.0]],
        edges,
        vp,
        vs,
        edges,
        perturb,
    )

    def exact(scale):
        p, s = vp * np.exp(scale * rates["P"]), vs * np.exp(scale * rates["S"])
        return np.r_[0.0, np.cumsum(np.diff(edges) * (1.0 / s - 1.0 / p))]

    central_derivative = (exact(1e-5) - exact(-1e-5)) / 2e-5
    np.testing.assert_allclose(correction[0], central_derivative, rtol=2e-9)
    np.testing.assert_array_equal(valid[0], True)
    np.testing.assert_array_equal(valid[1], False)
    np.testing.assert_array_equal(correction[1], 0.0)
    for samples in location.values():
        np.testing.assert_allclose(
            samples, np.repeat([[28.0, -100.0]], len(samples), axis=0)
        )


def test_lateral_anomaly_below_conversion_distinguishes_the_two_p_legs():
    radius, p = 6378.0, 0.055
    edges = np.array([0.0, 80.0, 200.0])
    vp, vs = np.array([8.0, 9.0]), np.array([4.5, 5.0])
    slope = 0.004

    def perturb(phase, depth, lat, lon):
        return slope * lon * (depth >= 80.0) if phase == "P" else 0.0

    correction, valid = spherical_ps_delay(
        0.0, 0.0, [p, 0.0], edges, vp, vs, [80.0], perturb, radius_km=radius
    )
    r = radius - (edges[:-1] + edges[1:]) / 2.0
    u = p * radius / r
    qp, qs = np.sqrt(vp**-2 - u * u), np.sqrt(vs**-2 - u * u)
    shift = u[0] * edges[1] / r[0] * (1 / qs[0] - 1 / qp[0])
    travel = np.diff(edges)[1] / (qp[1] * vp[1] ** 2)
    expected = slope * np.rad2deg(shift) * travel  # Ray angles increase westward.
    assert valid.item() and expected < 0.0
    assert correction.item() == pytest.approx(expected, abs=5e-15)

    with pytest.raises(ValueError, match="speed perturbation must be finite"):
        spherical_ps_delay(0.0, 0.0, [p, 0.0], edges, vp, vs, [80.0], lambda *_: np.nan)
