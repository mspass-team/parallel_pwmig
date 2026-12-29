"""A warped ray lattice interpolates affine phase and preserves support."""

from types import SimpleNamespace

import numpy as np

from pwmigpy.pwmig.incident_phase import IncidentPhase


def test_ps_phase_warped_lattice_hole_endpoints_and_receiver_datum():
    shape = (4, 4)
    depths = np.array([0.0, 20.0, 40.0])
    u, v = np.indices(shape).reshape(2, -1) * 100.0
    x = u[:, None] + 0.22 * depths
    y = v[:, None] - 0.43 * depths
    z = np.broadcast_to(depths, x.shape)
    xyz = np.stack((x, y, z), axis=-1)
    grad = np.array([0.026, -0.010, -0.12])
    phase = xyz @ grad
    values = np.concatenate(
        (phase[..., None], np.broadcast_to(grad, xyz.shape)), axis=-1
    )
    valid = np.ones(xyz.shape[:-1], dtype=bool)
    valid[u == 100.0, 1] = False
    atlas = IncidentPhase(
        SimpleNamespace(xyz=xyz, valid=valid),
        values,
        depths,
        shape,
        lateral_axes=np.eye(3)[:2],
    )

    q = np.array(
        [
            [55.0, 55.0, 0.0],  # Exact top, with a hole at the next depth.
            [55.0, 55.0, 10.0],  # Above part of the hole.
            [55.0, 55.0, 20.0],  # No triangle may cross the missing column.
            [258.0, 140.0, 30.0],  # Fully supported interpolation.
            [55.0, 55.0, 40.0],  # Deepest endpoint with no deeper layer.
            [420.0, 55.0, 20.0],  # Outside the aperture.
            [140.0, 50.0, 41.0],  # Outside the deepest layer.
            [255.0, 140.0, 30.0],  # S branch has no support here.
        ]
    )[None]
    p0 = np.array([4.2])
    stime = 1.0 + 0.25 * q[..., 2]
    incoming = np.ones(stime.shape, dtype=bool)
    incoming[0, -1] = False
    result = atlas.ps_phase(q, q[..., 2], stime, p0, s_supported=incoming)
    expected = np.array([[True, False, False, True, True, False, False, False]])
    np.testing.assert_array_equal(result.supported, expected)
    np.testing.assert_allclose(
        result.lag_s[expected], (q @ grad + stime - p0[:, None])[expected], atol=1e-12
    )
    np.testing.assert_allclose(
        result.incident_slowness_xyz_s_km[expected], np.broadcast_to(grad, (3, 3))
    )
    assert np.isnan(result.lag_s[~expected]).all()
