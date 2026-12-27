"""Apply measured direct-P residuals to a receiver-side incident wavefront."""

from dataclasses import dataclass

import numpy as np

from pwmigpy.pwmig.raytrace import (
    launch,
    radial_normal,
    surface_basis,
    trace_depth,
)


_EQUATOR_KM = 6378.139
_FLATTENING = 0.00335282


@dataclass(frozen=True)
class IncidentSurface:
    """Corrected boundary arrivals and upgoing launch slowness on EN axes."""

    phase_s: np.ndarray
    slowness_en_s_km: np.ndarray
    supported: np.ndarray


def _project_surface(lat, lon, center_lat, center_lon):
    center_e, center_n, center_radial = surface_basis(center_lat, center_lon)
    axes = np.stack((center_e, center_n))
    east, north, radial = surface_basis(lat, lon)
    radius = _EQUATOR_KM * (1.0 - _FLATTENING * np.sin(lat) ** 2)
    center_radius = _EQUATOR_KM * (1.0 - _FLATTENING * np.sin(center_lat) ** 2)
    tilt = -_EQUATOR_KM * _FLATTENING * np.sin(2.0 * lat) / radius
    xyz = radius[..., None] * radial
    position = (xyz - center_radius * center_radial) @ axes.T
    # Surface derivatives per east/north kilometre in the geocentric frame.
    # Moving north also changes the radius of the reference ellipsoid.
    chart_derivative = np.stack((east, north + tilt[..., None] * radial), axis=-2)
    return position, chart_derivative @ axes.T, tilt


def surface_xy_km(lat_deg, lon_deg, *, center_lat_deg, center_lon_deg):
    """Project receiver coordinates onto common local east and north axes."""
    lat, lon = np.broadcast_arrays(lat_deg, lon_deg)
    xy, _, _ = _project_surface(
        np.deg2rad(lat),
        np.deg2rad(lon),
        np.deg2rad(center_lat_deg),
        np.deg2rad(center_lon_deg),
    )
    return xy


def apply_direct_p_screen(
    screen,
    lat_deg,
    lon_deg,
    *,
    center_lat_deg,
    center_lon_deg,
    reference_phase_s,
    reference_slowness_en_s_km,
    surface_speed_km_s,
):
    """Return the corrected direct-P clock and launch for surface ray labels.

    A positive measured residual is a late P arrival. The screen must expose
    predict(xy_km) with phase_s, its east/north derivatives slowness_s_km,
    and a supported mask. Fit the screen on coordinates from surface_xy_km
    with the same center. Phase corrections apply to the incident surface
    label and receiver P datum. S waveforms and S launch labels stay fixed.
    The returned east/north launch is consistent with the eikonal equation
    on the reference ellipsoid. Unsupported and near-critical launches are
    marked unavailable.
    """
    lat, lon = np.broadcast_arrays(lat_deg, lon_deg)
    if not (
        np.isfinite(lat).all()
        and np.isfinite(lon).all()
        and np.isfinite(center_lat_deg)
        and np.isfinite(center_lon_deg)
        and np.max(np.abs(lat), initial=0.0) <= 90.0
        and abs(center_lat_deg) <= 90.0
    ):
        raise ValueError("Expected finite receiver and center latitudes and longitudes")
    shape = lat.shape
    phase = np.asarray(reference_phase_s, dtype=float)
    slowness = np.asarray(reference_slowness_en_s_km, dtype=float)
    speed = np.broadcast_to(np.asarray(surface_speed_km_s, dtype=float), shape)
    if phase.shape != shape or slowness.shape != (*shape, 2):
        raise ValueError("Reference phase and slowness must match receiver locations")
    xy, jacobian, tilt = _project_surface(
        np.deg2rad(lat),
        np.deg2rad(lon),
        np.deg2rad(center_lat_deg),
        np.deg2rad(center_lon_deg),
    )
    prediction = screen.predict(xy.reshape(-1, 2))
    residual_s = np.asarray(prediction.phase_s, dtype=float)
    residual_gradient = np.asarray(prediction.slowness_s_km, dtype=float)
    supported = np.asarray(prediction.supported)
    if (
        residual_s.shape != (lat.size,)
        or residual_gradient.shape != (lat.size, 2)
        or supported.shape != (lat.size,)
        or supported.dtype != np.dtype(bool)
    ):
        raise ValueError("Invalid direct-P prediction dimensions or support mask")
    delta = np.einsum(
        "...ij,...j->...i", jacobian, residual_gradient.reshape(*shape, 2)
    )
    epsilon = 1.0e-12
    slow = np.divide(1.0, speed, out=np.full(shape, np.nan), where=speed > 0)
    ref_e, ref_n = np.moveaxis(slowness, -1, 0)
    square = slow**2 - ref_e**2 - ref_n**2
    ref_u = np.sqrt(np.where(square > epsilon * slow**2, square, np.nan))
    metric = np.hypot(1.0, tilt)
    tangential_e = ref_e + delta[..., 0]
    tangential_n = (ref_n + tilt * ref_u + delta[..., 1]) / metric
    square = slow**2 - tangential_e**2 - tangential_n**2
    outward = np.sqrt(np.where(square > epsilon * slow**2, square, np.nan))
    new_n = (tangential_n - tilt * outward) / metric
    new_u = (outward + tilt * tangential_n) / metric
    corrected = np.stack((tangential_e, new_n), axis=-1)
    # Keep the original launch exactly when the boundary perturbation is constant.
    corrected = np.where((delta == 0.0).all(axis=-1)[..., None], slowness, corrected)
    corrected_phase = phase + residual_s.reshape(shape)
    support = (
        supported.reshape(shape)
        & np.isfinite(corrected_phase)
        & np.isfinite(corrected).all(axis=-1)
        & np.isfinite(ref_u)
        & (new_u > 0)
    )
    return IncidentSurface(
        np.where(support, corrected_phase, np.nan),
        np.where(support[..., None], corrected, np.nan),
        support,
    )


def trace_incident_phase(
    model,
    lat_deg,
    lon_deg,
    radius_km,
    boundary,
    depths_km,
    *,
    inward=radial_normal,
    step_km=2.5,
):
    """Trace corrected boundary labels downwards to reconstruct the upgoing P phase.

    Receivers are one-dimensional arrays. The return values are a Rays object
    and P phase/gradient samples with last-axis layout [time, x, y, z].
    Time is the corrected surface arrival minus P travel time. The gradient
    is upgoing and expressed in the same Cartesian frame as the ray. A sample
    outside velocity or screen support is NaN.
    """
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    radius = np.asarray(radius_km, dtype=float)
    if (
        lat.ndim != 1
        or any(
            np.shape(v) != lat.shape
            for v in (lon, radius, boundary.phase_s, boundary.supported)
        )
        or np.shape(boundary.slowness_en_s_km) != (len(lat), 2)
    ):
        raise ValueError("Incident ray coordinates and boundary arrays do not match")
    slow = np.where(boundary.supported[:, None], boundary.slowness_en_s_km, np.nan)
    start, tangent = launch(lat, lon, radius, slow, model)
    rays = trace_depth(model, start, tangent, depths_km, inward=inward, step=step_km)
    samples = np.full((*rays.valid.shape, 4), np.nan)
    if rays.valid.any():
        speed, _, supported = model(rays.xyz[rays.valid])
        speed = np.asarray(speed, dtype=float)
        supported = np.asarray(supported, dtype=bool)
        valid = supported & np.isfinite(speed) & (speed > 0.0)
        phase = boundary.phase_s[:, None] - rays.travel
        values = np.full((len(speed), 4), np.nan)
        values[valid, 0] = phase[rays.valid][valid]
        values[valid, 1:] = -rays.tangent[rays.valid][valid] / speed[valid, None]
        samples[rays.valid] = values
    return rays, samples
