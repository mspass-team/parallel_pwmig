"""First-order Ps differential timing on fixed spherical reference rays."""

import numpy as np

_CHUNK_SAMPLES = 1 << 15


def _finite(values, name):
    array = np.asanyarray(values)
    if array.dtype.kind not in "biuf" or np.ma.is_masked(array):
        raise ValueError(f"{name} must contain unmasked real numbers")
    array = np.asarray(array, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _receiver_frame(latitude, longitude, slowness, magnitude):
    sl, cl = np.sin(latitude), np.cos(latitude)
    so, co = np.sin(longitude), np.cos(longitude)
    position = np.array([cl * co, cl * so, sl])
    east = np.array([-so, co, 0.0])
    north = np.array([-sl * co, -sl * so, cl])
    if magnitude == 0:
        return position, east  # A radial ray never uses the tangent.
    return position, -(slowness[0] * east + slowness[1] * north) / magnitude


def _step_geometry(horizontal, q, dr, speed, radius):
    step_angle = horizontal * dr / (q * radius)
    angle = np.r_[0.0, np.cumsum(step_angle)]
    step_time = dr / (q * speed**2)
    return angle, (angle[:-1] + angle[1:]) * 0.5, step_time


def _sample(callback, phase, depth, angle, position, tangent):
    points = np.cos(angle)[:, None] * position + np.sin(angle)[:, None] * tangent
    x, y, z = points.T
    lat = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    lon = np.rad2deg(np.arctan2(y, x))
    result = _finite(callback(phase, depth, lat, lon), f"{phase} speed perturbation")
    if result.shape not in ((), depth.shape):
        raise ValueError(
            "The speed callback must return one value per ray sample or a scalar"
        )
    return np.broadcast_to(result, depth.shape)


def spherical_ps_delay(
    station_latitude_deg,
    station_longitude_deg,
    p_en_s_km,
    depth_edges_km,
    vp,
    vs,
    target_depths_km,
    sample_delta_log_speed,
    *,
    radius_km=6378.164,
):
    """Return differential Ps time corrections in seconds and their validity.

    Station coordinates are in degrees. Incident east/north slowness is
    in s/km at the surface and can be shared or supplied per station.
    Depth edges start at zero and end at the fixed incident P datum. Vp
    and Vs in km/s are constant over each quadrature interval. All target
    depths must be among the edges.

    The vectorized callback receives (phase, depth_km, latitude_deg,
    longitude_deg). Phase is "P" or "S". Return finite delta log speeds,
    a scalar or a value per point. A finite extension outside the model
    is the caller's responsibility. No missing value is filled.

    Trace the two fixed reference rays backward along the local incident
    great circle, using the conserved angular slowness. The first-order
    time correction is the P perturbation from the datum to the
    conversion point minus that from the datum to the receiver, plus
    the S perturbation from the conversion point to the receiver. The P
    conversion leg shares the reference P ray parameter and is shifted
    along the great circle to meet the specular S leg. Vertical incidence
    uses radial rays. Neither path is bent by the perturbation.

    Both arrays have shape (station, target depth). Where the P ray
    turns before the datum or the S ray turns before the target, the
    mask is false and the correction is zero. Mask those rows or depths
    when adding the correction to existing Ps image lags.
    """
    latitude, longitude = np.broadcast_arrays(
        np.atleast_1d(_finite(station_latitude_deg, "station latitude")),
        np.atleast_1d(_finite(station_longitude_deg, "station longitude")),
    )
    if latitude.ndim != 1 or not latitude.size or np.any(np.abs(latitude) > 90):
        raise ValueError(
            "Station coordinates must be nonempty vectors with valid latitudes"
        )
    latitude = np.deg2rad(latitude)
    longitude = np.deg2rad(np.remainder(longitude, 360.0))
    vectors = _finite(p_en_s_km, "incident east/north slowness")
    if vectors.shape not in ((2,), (len(latitude), 2)):
        raise ValueError("Incident slowness must be a vector or one vector per station")
    vectors = np.broadcast_to(vectors, (len(latitude), 2))

    edges = _finite(depth_edges_km, "depth edges")
    radius = _finite(radius_km, "radius")
    if (
        radius.ndim != 0
        or edges.ndim != 1
        or len(edges) < 2
        or edges[0] != 0
        or np.any(np.diff(edges) <= 0)
        or edges[-1] >= radius
    ):
        raise ValueError(
            "Depth edges must increase from zero to a datum above the sphere center"
        )
    thickness = np.diff(edges)
    midpoint = edges[:-1] + thickness * 0.5
    r = radius - midpoint
    vp, vs = _finite(vp, "Vp"), _finite(vs, "Vs")
    if (
        vp.shape != thickness.shape
        or vs.shape != thickness.shape
        or np.any((vs <= 0) | (vp <= vs))
    ):
        raise ValueError("Each depth interval requires physical Vp > Vs > 0")
    targets = _finite(target_depths_km, "target depths")
    if targets.ndim != 1 or not targets.size:
        raise ValueError("Target depths must be a nonempty vector")
    indices = np.searchsorted(edges, targets)
    if np.any(indices >= len(edges)) or not np.array_equal(edges[indices], targets):
        raise ValueError("Each target depth must be a quadrature edge")
    if not callable(sample_delta_log_speed):
        raise ValueError("sample_delta_log_speed must be callable")

    correction = np.zeros((len(latitude), len(targets)))
    valid = np.zeros_like(correction, dtype=bool)
    step = np.arange(len(thickness))
    chunk = max(1, _CHUNK_SAMPLES // len(step))
    for row, (lat, lon, vector) in enumerate(
        zip(latitude, longitude, vectors, strict=True)
    ):
        magnitude = float(np.hypot(*vector))
        with np.errstate(over="ignore"):
            horizontal = magnitude * (radius / r)
            qp2, qs2 = vp**-2 - horizontal**2, vs**-2 - horizontal**2
        if not np.all(qp2 > 0):
            continue
        first_turn = np.flatnonzero(qs2 <= 0)
        s_intervals = first_turn[0] if first_turn.size else len(step)
        valid[row] = indices <= s_intervals
        eligible = np.flatnonzero(valid[row] & (indices > 0))
        if not eligible.size:
            continue

        position, tangent = _receiver_frame(lat, lon, vector, magnitude)
        p_end, p_mid, p_time = _step_geometry(
            horizontal, np.sqrt(qp2), thickness, vp, r
        )
        last = indices[eligible].max()
        keep = slice(last)
        s_end, s_mid, s_time = _step_geometry(
            horizontal[keep], np.sqrt(qs2[keep]), thickness[keep], vs[keep], r[keep]
        )
        dp_receiver = (
            -_sample(sample_delta_log_speed, "P", midpoint, p_mid, position, tangent)
            @ p_time
        )
        ds = -np.r_[
            0.0,
            np.cumsum(
                _sample(
                    sample_delta_log_speed,
                    "S",
                    midpoint[keep],
                    s_mid,
                    position,
                    tangent,
                )
                * s_time
            ),
        ]
        for start in range(0, len(eligible), chunk):
            use = eligible[start : start + chunk]
            below = indices[use]
            target, interval = np.nonzero(step >= below[:, None])
            shift = s_end[below] - p_end[below]
            dp_cp = np.zeros(len(use))
            if target.size:
                delta = _sample(
                    sample_delta_log_speed,
                    "P",
                    midpoint[interval],
                    p_mid[interval] + shift[target],
                    position,
                    tangent,
                )
                dp_cp = -np.bincount(
                    target, weights=delta * p_time[interval], minlength=len(use)
                )
            correction[row, use] = dp_cp - dp_receiver + ds[below]
    if not np.isfinite(correction).all():
        raise ValueError("Ps timing corrections are not representable")
    return correction, valid
