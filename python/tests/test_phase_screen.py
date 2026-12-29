"""Analytic direct-P boundary correction on the migration receiver frame."""

from types import SimpleNamespace

import numpy as np

from pwmigpy.pwmig.phase_screen import apply_direct_p_screen, surface_xy_km


class AffineScreen:
    def __init__(self, coefficient, offset=0.0):
        self.coefficient = np.asarray(coefficient)
        self.offset = offset

    def predict(self, xy_km):
        return SimpleNamespace(
            phase_s=xy_km @ self.coefficient + self.offset,
            slowness_s_km=np.broadcast_to(self.coefficient, xy_km.shape),
            supported=xy_km[:, 0] < 250.0,
        )


def test_affine_screen_matches_boundary_derivatives_and_masks_critical_launch():
    lat, lon = np.array([38.0, 42.0, 40.0]), np.array([-99.0, -101.0, -92.0])
    center = dict(center_lat_deg=40.0, center_lon_deg=-100.0)
    speed = 8.0
    nominal = np.broadcast_to([0.045, -0.012], (len(lat), 2))
    reference_phase = np.array([11.0, 7.5, 14.0])
    options = dict(
        **center,
        reference_phase_s=reference_phase,
        reference_slowness_en_s_km=nominal,
        surface_speed_km_s=speed,
    )
    screen = AffineScreen([0.003, -0.002])
    corrected = apply_direct_p_screen(screen, lat, lon, **options)
    np.testing.assert_array_equal(corrected.supported, [True, True, False])
    valid = corrected.supported
    xy = surface_xy_km(lat, lon, **center)
    predicted = corrected.phase_s - reference_phase
    np.testing.assert_allclose(predicted[valid], screen.predict(xy).phase_s[valid])
    # Recover the north derivative along the actual elliptical surface from
    # the geocentric horizontal output and the eikonal vertical component.
    p = corrected.slowness_en_s_km[valid]
    old = nominal[valid]
    vertical = np.sqrt(speed**-2 - np.sum(p * p, axis=1))
    old_vertical = np.sqrt(speed**-2 - np.sum(old * old, axis=1))
    a = np.deg2rad(lat[valid])
    radius = 6378.139 * (1.0 - 0.00335282 * np.sin(a) ** 2)
    tilt = -6378.139 * 0.00335282 * np.sin(2.0 * a) / radius
    d = 0.1
    de = np.rad2deg(d / (radius * np.cos(a)))
    dn = np.rad2deg(d / radius)
    finite_difference = []
    for dl, dp in ((0.0, de), (dn, 0.0)):
        plus = surface_xy_km(lat[valid] + dl, lon[valid] + dp, **center)
        minus = surface_xy_km(lat[valid] - dl, lon[valid] - dp, **center)
        finite_difference.append((plus - minus) @ screen.coefficient / (2.0 * d))
    np.testing.assert_allclose(p[:, 0] - old[:, 0], finite_difference[0], atol=2e-11)
    np.testing.assert_allclose(
        p[:, 1] - old[:, 1] + tilt * (vertical - old_vertical),
        finite_difference[1],
        atol=2e-11,
    )
    gauged = apply_direct_p_screen(
        AffineScreen(screen.coefficient, 13.0), lat, lon, **options
    )
    np.testing.assert_array_equal(corrected.slowness_en_s_km, gauged.slowness_en_s_km)
    np.testing.assert_allclose(gauged.phase_s[valid] - corrected.phase_s[valid], 13.0)
    critical = apply_direct_p_screen(AffineScreen([0.4, 0.0]), lat, lon, **options)
    assert not critical.supported.any()
