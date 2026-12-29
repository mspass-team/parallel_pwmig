"""Signed single-scattering P-to-S Kirchhoff geometry for a layered background."""

import numpy as np


def _real(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _positive(value, name):
    value = _real(value, name)
    if value.ndim != 0 or value <= 0:
        raise ValueError(f"{name} must be a positive scalar")
    return float(value)


def ps_boundary_wavelet(pulse, dt):
    """Return the positive time derivative of an odd, zero-centered pulse.

    Centered differences act on the zero extension and retain one extra
    sample on each side. The time origin stays at the center. With the
    exp(-i omega t) Fourier transform the derivative has phase +i omega
    at low frequency. This sign accompanies the positive-down depth
    derivative of log(Vs).
    """
    pulse = _real(pulse, "pulse")
    dt = _positive(dt, "dt")
    if pulse.ndim != 1 or not pulse.size % 2:
        raise ValueError("pulse must be a one-dimensional odd-length array")
    response = np.convolve(pulse, [0.5, 0.0, -0.5]) / dt
    if not np.isfinite(response).all():
        raise ValueError("pulse derivative is not representable")
    return response


def _slowness(speed, horizontal):
    # This root avoids cancellation at the propagation cutoff.
    scaled = speed * horizontal
    return np.sqrt(np.maximum(0.0, (1.0 - scaled) * (1.0 + scaled))) / speed


def _moveout(tangent, weighted_ratios, inclination):
    """Return radial distance and its derivative in the fastest-layer angle."""
    distance = np.zeros_like(tangent)
    derivative = np.zeros_like(tangent)
    for weight, bend in zip(weighted_ratios, inclination):
        denominator = np.hypot(1.0, bend * tangent)
        distance += weight * (tangent / denominator)
        derivative += ((weight / denominator) / denominator) / denominator
    return distance, derivative


def _ray(distance, thickness, speeds, *, derivatives=False):
    """Invert offset for the unique propagating direct S branch."""
    fastest = speeds.max()
    ratios = speeds / fastest
    bends = np.sqrt((1.0 - ratios) * (1.0 + ratios))

    # t = tan(theta_fastest). This parameter reaches arbitrarily large
    # offsets without subtracting nearly equal squared slownesses.
    if np.all(bends == 0.0) and not derivatives:
        total = thickness.sum()
        length = np.hypot(total, distance)
        q = total / length / fastest
        return distance / length / fastest, length / fastest, q, q, q / length

    weights = thickness * ratios
    lower = distance / weights.sum()
    upper = distance / thickness[bends == 0.0].sum()
    tangent = lower.copy()
    tolerance = 2e-12 * np.maximum(1.0, distance)
    for _ in range(52):
        offset, slope = _moveout(tangent, weights, bends)
        residual = offset - distance
        settled = abs(residual) <= tolerance
        if np.all(settled):
            break
        lower = np.where(residual < 0.0, tangent, lower)
        upper = np.where(residual > 0.0, tangent, upper)
        newton = tangent - residual / slope
        candidate = np.where(
            (newton > lower) & (newton < upper), newton, lower + 0.5 * (upper - lower)
        )
        tangent = np.where(settled, tangent, candidate)
    else:
        raise ValueError("Cannot resolve the refracted S ray at the supplied offsets")

    cosine_inverse = np.hypot(1.0, tangent)
    ps = (tangent / cosine_inverse) / fastest
    travel = np.zeros_like(tangent)
    transverse = np.zeros_like(tangent)
    radial = np.zeros_like(tangent)
    if derivatives:
        transverse_p = np.zeros_like(tangent)
        radial_p = np.zeros_like(tangent)
    for h, speed, bend in zip(thickness, speeds, bends):
        inv_q = speed * (cosine_inverse / np.hypot(1.0, bend * tangent))
        h_over_q = h * inv_q
        travel += h_over_q / speed**2
        transverse += h_over_q
        piece = h_over_q * (inv_q / speed) ** 2
        radial += piece
        if derivatives:
            transverse_p += h_over_q * inv_q**2
            radial_p += piece * inv_q**2
    surface_q = (np.hypot(1.0, bends[0] * tangent) / cosine_inverse) / speeds[0]
    deepest_q = (np.hypot(1.0, bends[-1] * tangent) / cosine_inverse) / speeds[-1]
    # The local q factor is applied after selecting the scatterer material.
    inv_sqrt_det = 1.0 / (np.sqrt(transverse) * np.sqrt(radial))
    values = (ps, travel, surface_q, deepest_q, inv_sqrt_det)
    if not derivatives:
        return values
    dp_dr = 1.0 / radial
    curvature = ps * (transverse_p / transverse + 3.0 * radial_p / radial)
    slopes = (
        dp_dr,
        ps,
        -ps * dp_dr / surface_q,
        -ps * dp_dr / deepest_q,
        -0.5 * inv_sqrt_det * curvature * dp_dr,
    )
    return np.stack(values), np.stack(slopes)


def _hermite(query, left, right, value_l, value_r, slope_l, slope_r):
    step = right - left
    u = (query - left) / step
    return (1 - u) ** 2 * ((1 + 2 * u) * value_l + u * step * slope_l) + u**2 * (
        (3 - 2 * u) * value_r - (1 - u) * step * slope_r
    )


def _ray_table(maximum, thickness, speeds):
    """Cache a depth's radial ray map, refining against exact Snell rays."""
    # Receivers share this smooth radial map even when azimuth and incident
    # slowness differ. Check its Hermite interpolation on exact interior rays.
    # If refinement exhausts its bound, the caller solves the rays exactly.
    grid = np.linspace(0.0, maximum, 17)
    value, slope = _ray(grid, thickness, speeds, derivatives=True)
    fractions = np.array([0.25, 0.50, 0.75])[:, None]
    floor = np.array([2e-10, 1e-7, 1e-11, 1e-11, 0.0])[:, None, None]
    relative = np.array([0.0, 0.0, 2e-7, 2e-7, 2e-7])[:, None, None]
    for _ in range(14):
        left, right = grid[:-1], grid[1:]
        probe = left + fractions * (right - left)
        exact, exact_slope = _ray(probe, thickness, speeds, derivatives=True)
        approx = _hermite(
            probe,
            left,
            right,
            value[:, None, :-1],
            value[:, None, 1:],
            slope[:, None, :-1],
            slope[:, None, 1:],
        )
        refine = np.any(
            abs(exact - approx) > floor + relative * abs(exact), axis=(0, 1)
        )
        if not np.any(refine):
            return grid, value, slope
        if len(grid) + np.count_nonzero(refine) > 4096:
            break
        combined = np.r_[grid, probe[1, refine]]
        order = np.argsort(combined)
        grid = combined[order]
        value = np.concatenate((value, exact[:, 1, refine]), axis=1)[:, order]
        slope = np.concatenate((slope, exact_slope[:, 1, refine]), axis=1)[:, order]
    return None


def _table_ray(distance, table):
    grid, value, slope = table
    left = np.clip(np.searchsorted(grid, distance, side="right") - 1, 0, len(grid) - 2)
    right = left + 1
    return _hermite(
        distance,
        grid[left],
        grid[right],
        value[:, left],
        value[:, right],
        slope[:, left],
        slope[:, right],
    )


def _signed_gain(px, py, p, rx, ry, ps, q_top, qp, qs, vp, vs, surface_vs, component):
    """Return the radiation factor, using the transported receiver measurement."""
    along_e, along_n = (px / p, py / p) if p else (1.0, 0.0)
    if component == "SV":
        horizontal = surface_vs * _slowness(surface_vs, p)
        rec_e, rec_n, rec_z = horizontal * along_e, horizontal * along_n, surface_vs * p
    else:
        rec_e, rec_n, rec_z = -along_n, along_e, 0.0

    # The ray plane is vertical throughout a horizontally layered model.
    # Its SH basis stays fixed and its SV basis follows the refracted S
    # tangent. Project the fixed receiver axis on those bases at emergence.
    sv_projection = surface_vs * (q_top * (rec_e * rx + rec_n * ry) + ps * rec_z)
    sh_projection = -rec_e * ry + rec_n * rx
    e_e = sv_projection * vs * qs * rx - sh_projection * ry
    e_n = sv_projection * vs * qs * ry + sh_projection * rx
    e_z = sv_projection * vs * ps

    s_dot = ps * (rx * px + ry * py) + qs * qp
    return 2.0 * vp * (e_e * px + e_n * py - e_z * qp) * s_dot


def _edge_taper(fraction):
    return np.cos(0.5 * np.pi * np.clip(fraction, 0.0, 1.0)) ** 2 * (fraction < 1.0)


def layered_ps_geometry(
    station_xy_km,
    image_xy_km,
    depths_km,
    p_en_s_km,
    tops_km,
    vp,
    vs,
    *,
    cell_area_km2,
    component="SV",
    max_residual_s_km=None,
):
    """Return differential lag (s) and signed gain for one Cartesian Ps phase.

    Positions and horizontal slownesses are ordered east, north. Positive
    depth is down. Layer tops start at zero, are strictly increasing, and
    each layer has constant Vp and Vs (km/s). The last layer extends to
    arbitrary depth. The model describes background velocities. Do not
    insert the sought scattering boundaries in it. Positions at a layer
    top use the material below for the local radiation. Incident slowness
    can be a common two-vector or one two-vector per receiver.

    Both outputs have shape (nsta, *image_xy_km.shape[:-1], nz).
    The lag is the S travel time minus the horizontal incident phase from
    image to receiver and the vertical incident P phase. Gain multiplies
    the signed boundary-strength field (integrated positive-down derivative
    of log Vs at fixed density and Vp) and the differentiated pulse from
    ps_boundary_wavelet.

    Spreading uses the layered ray-map determinant and local S vertical
    slowness. This is locally plane-wave normalized and reduces to 1/ray
    length in a homogeneous half-space. It omits relative transmission
    coefficients from velocity jumps, free-surface effects, and later paths.
    For stacks of many layers, a radial table can share Snell ray solutions
    between receivers. Its interpolant is checked against exact interior rays
    for time, slowness and spreading.
    The receiver SV/SH axes use the incident horizontal azimuth and surface
    Vs. Exact vertical P incidence uses east for SV and north for SH.
    Depth zero and evanescent rays have zero lag and gain. The gain
    smoothly drops to zero from 10% to 5% of the local planar phase slope
    magnitude to exclude the singular near-zero depth derivative. With a
    residual-slowness limit the aperture is unity through 70% of the limit
    and tapers to zero at the limit. At a layer top the local spreading
    also tapers between local ray cosines 0.01 and 0.005 on the lower side,
    where the zero-length lower segment permits critical refraction.
    """
    station = _real(station_xy_km, "station_xy_km")
    image = _real(image_xy_km, "image_xy_km")
    depth = _real(depths_km, "depths_km")
    incident = _real(p_en_s_km, "p_en_s_km")
    tops = _real(tops_km, "tops_km")
    vp = _real(vp, "vp")
    vs = _real(vs, "vs")
    if station.ndim != 2 or station.shape[1] != 2 or not len(station):
        raise ValueError("station_xy_km must have shape (nsta, 2)")
    if image.ndim == 0 or image.shape[-1] != 2 or not image.size:
        raise ValueError("image_xy_km must have shape (..., 2) with at least one point")
    if incident.shape not in ((2,), station.shape):
        raise ValueError("p_en_s_km must have shape (2,) or (nsta, 2)")
    if (
        depth.ndim != 1
        or not depth.size
        or depth[0] < 0.0
        or np.any(np.diff(depth) <= 0.0)
    ):
        raise ValueError("depths_km must be nonnegative and strictly increasing")
    if (
        tops.ndim != 1
        or not tops.size
        or tops[0] != 0.0
        or np.any(np.diff(tops) <= 0.0)
        or vp.shape != tops.shape
        or vs.shape != tops.shape
        or np.any(vs <= 0.0)
        or np.any(vp <= vs)
    ):
        raise ValueError("layer tops must increase from zero with physical Vp > Vs > 0")
    if component not in ("SV", "SH"):
        raise ValueError("component must be 'SV' or 'SH'")
    area = _positive(cell_area_km2, "cell_area_km2")
    if max_residual_s_km is not None:
        max_residual_s_km = _positive(max_residual_s_km, "max_residual_s_km")

    # Cache only the 1-D depth geometry. Ray temporaries are scoped to one
    # receiver and one depth, without a receiver x image x depth x layer array.
    layers = np.searchsorted(tops, depth, side="right") - 1
    interfaces = np.r_[tops, np.inf]
    thicknesses = [
        np.diff(np.r_[interfaces[: layer + 1], z]) for layer, z in zip(layers, depth)
    ]
    flat_xy = image.reshape(-1, 2)
    ray_tables = [None] * len(depth)
    if len(tops) >= 16 and len(station) * len(flat_xy) >= 512:
        max_offsets = np.maximum(
            abs(station.max(axis=0) - flat_xy.min(axis=0)),
            abs(flat_xy.max(axis=0) - station.min(axis=0)),
        )
        max_distance = np.hypot(*max_offsets)
        if not np.isfinite(max_distance):
            raise ValueError("receiver-image offsets are not representable")
        if max_distance > 0.0:
            for index, (layer, thickness) in enumerate(zip(layers, thicknesses)):
                active = thickness > 0.0
                if np.count_nonzero(active) >= 16:
                    ray_tables[index] = _ray_table(
                        max_distance, thickness[active], vs[: layer + 1][active]
                    )
    lag = np.zeros((len(station), len(flat_xy), len(depth)))
    gain = np.zeros_like(lag)
    incident = np.broadcast_to(incident, station.shape)
    for receiver, (xy, (pe, pn)) in enumerate(zip(station, incident)):
        p = np.hypot(pe, pn)
        if p * vp[0] >= 1.0:
            continue
        offsets_e, offsets_n = (xy - flat_xy).T
        distance = np.hypot(offsets_e, offsets_n)
        if not np.isfinite(distance).all():
            raise ValueError("receiver-image offsets are not representable")
        direction_e = np.divide(
            offsets_e, distance, out=np.ones_like(distance), where=distance > 0.0
        )
        direction_n = np.divide(
            offsets_n, distance, out=np.zeros_like(distance), where=distance > 0.0
        )
        shift = pe * offsets_e + pn * offsets_n
        qp_layers = _slowness(vp, p)
        propagating_depth = np.logical_and.accumulate(p * vp < 1.0)
        for index, (layer, thickness) in enumerate(zip(layers, thicknesses)):
            if not propagating_depth[layer] or depth[index] == 0.0:
                continue
            active = thickness > 0.0
            table = ray_tables[index]
            if table is None:
                ps, travel, q_top, q_deep, spreading = _ray(
                    distance, thickness[active], vs[: layer + 1][active]
                )
            else:
                ps, travel, q_top, q_deep, spreading = _table_ray(distance, table)
            vp_local, vs_local = vp[layer], vs[layer]
            if table is not None and not active[-1]:
                # Resolve the lower-side propagation decision with exact rays
                # where the interpolated pS is near its tolerance at cutoff.
                near_cutoff = abs(ps - 1.0 / vs_local) <= 4e-10
                if near_cutoff.any():
                    exact = _ray(
                        distance[near_cutoff],
                        thickness[active],
                        vs[: layer + 1][active],
                    )
                    for field, values in zip(
                        (ps, travel, q_top, q_deep, spreading), exact
                    ):
                        field[near_cutoff] = values
            # When the local layer has positive thickness, its subcritical
            # q is enforced by the inversion. At a layer top, the zero-length
            # lower segment did not constrain the ray.
            qs = q_deep if active[-1] else _slowness(vs_local, ps)
            qp = qp_layers[layer]
            valid = qs > 0.0
            tau_z = qs - qp
            specular_slope = _slowness(vs_local, p) - qp
            relative_slope = abs(tau_z) / specular_slope
            illuminated = valid & (relative_slope > 0.05)
            taper = _edge_taper((0.10 - relative_slope) / 0.05)
            if not active[-1]:
                taper *= _edge_taper((0.01 - vs_local * qs) / 0.005)
                illuminated &= taper > 0.0
            if max_residual_s_km is not None:
                residual = np.hypot(ps * direction_e - pe, ps * direction_n - pn)
                taper *= _edge_taper((residual / max_residual_s_km - 0.70) / 0.30)
                illuminated &= taper > 0.0
            radiation = _signed_gain(
                pe,
                pn,
                p,
                direction_e,
                direction_n,
                ps,
                q_top,
                qp,
                qs,
                vp_local,
                vs_local,
                vs[0],
                component,
            )
            inverse_range = np.divide(spreading, qs, out=np.zeros_like(qs), where=valid)
            lag[receiver, :, index] = np.where(
                valid, travel - shift - qp_layers[: layer + 1] @ thickness, 0.0
            )
            gain[receiver, :, index] = np.divide(
                radiation * inverse_range * taper * (area / (2.0 * np.pi)),
                tau_z,
                out=np.zeros_like(tau_z),
                where=illuminated,
            )
    if not np.isfinite(lag).all() or not np.isfinite(gain).all():
        raise ValueError("Kirchhoff lags or gains are not representable")
    shape = (len(station), *image.shape[:-1], len(depth))
    return lag.reshape(shape), gain.reshape(shape)


def layered_ps_response(
    station_xy_km,
    image_xy_km,
    depths_km,
    p_en_s_km,
    tops_km,
    vp,
    vs,
    *,
    wavelet,
    dt,
    cell_area_km2,
    component="SV",
    max_residual_s_km=None,
    excess_lag_decay_hz=None,
):
    """Return paired lag, gain, and wavelet for a layered Ps response.

    Supply the undifferentiated receiver wavelet, shared or per observation.
    By default this uses the ordinary positive temporal derivative and
    layered ray gains. A positive `excess_lag_decay_hz` sets the inverse
    decay time to `a = 2*pi*excess_lag_decay_hz`, in reciprocal seconds.
    Each receiver and depth uses its layered specular Ps lag as reference.
    The ray gain is then multiplied by `exp(-a * max(lag - specular_lag, 0))`
    and the wavelet operator becomes the centered derivative plus `a`
    times the original pulse. Pass all three outputs together to
    `PsKirchhoff` or `PsKirchhoff.from_ensemble`. The original
    residual-slowness taper still applies. The receiving operator owns
    clock validation and complete-wavelet recording support.

    This compensation follows the paraxial two-dimensional stationary-phase
    integral over excess lag, with Fourier response `1 / (a + i*omega)`
    for exponential decay. It assumes a horizontally stratified background
    and receiver-local incident plane phase. It does not apply a lateral
    phase correction or fit an observed interface.
    """
    from .kirchhoff import _wavelets

    dt = _positive(dt, "dt")
    rate = 0.0
    if excess_lag_decay_hz is not None:
        rate = 2 * np.pi * _positive(excess_lag_decay_hz, "excess_lag_decay_hz")
        if not np.isfinite(rate):
            raise ValueError("Excess-lag decay rate is not representable")
    lag, gain = layered_ps_geometry(
        station_xy_km,
        image_xy_km,
        depths_km,
        p_en_s_km,
        tops_km,
        vp,
        vs,
        cell_area_km2=cell_area_km2,
        component=component,
        max_residual_s_km=max_residual_s_km,
    )
    if rate:
        tops = np.asarray(tops_km, dtype=float)
        depth = np.asarray(depths_km, dtype=float)[:, None]
        thickness = np.maximum(0.0, np.minimum(depth, np.r_[tops[1:], np.inf]) - tops)
        incident = np.broadcast_to(np.asarray(p_en_s_km, dtype=float), (len(lag), 2))
        horizontal = np.hypot(incident[:, 0], incident[:, 1])[:, None]
        qp = _slowness(np.asarray(vp, dtype=float), horizontal)
        qs = _slowness(np.asarray(vs, dtype=float), horizontal)
        specular = (qs - qp) @ thickness.T
        for ray_lag, ray_gain, reference in zip(lag, gain, specular, strict=True):
            ray_gain *= np.exp(-rate * np.maximum(ray_lag - reference, 0.0))

    def response(pulse):
        result = ps_boundary_wavelet(pulse, dt)
        if rate:
            result[1:-1] += rate * pulse
        if not np.isfinite(result).all():
            raise ValueError("Compensated wavelet is not representable")
        return result

    pulses = _wavelets(wavelet, len(lag))
    # The shared-pulse case needs only one derivative and one copy.
    if all(pulse is pulses[0] for pulse in pulses):
        filtered = response(pulses[0])
    else:
        filtered = [response(pulse) for pulse in pulses]
    return lag, gain, filtered


def layered_ps_kirchhoff(*geometry, dt, t0, npts, **options):
    """Build a PsKirchhoff operator for sampled arrays.

    Geometry and options are those of `layered_ps_response`. The time
    interval is in seconds and t0 may be scalar or one start per trace.
    For a live MsPASS ensemble use `layered_ps_response` with
    `PsKirchhoff.from_ensemble` to check trace clocks and receiver order.
    """
    from .kirchhoff import PsKirchhoff

    lag, gain, filtered = layered_ps_response(*geometry, dt=dt, **options)
    return PsKirchhoff(lag, gain, filtered, dt, t0, npts)
