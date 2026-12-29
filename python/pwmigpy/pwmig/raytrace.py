"""Trace receiver-launched isotropic rays in Cartesian km at fixed depths."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rays:
    xyz: np.ndarray
    tangent: np.ndarray
    travel: np.ndarray
    valid: np.ndarray


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    finite = np.isfinite(vector).all(axis=-1, keepdims=True)
    safe = np.where(finite, vector, 0.0)
    scale = abs(safe).max(axis=-1, keepdims=True)
    scaled = np.divide(safe, scale, out=np.zeros_like(safe), where=scale > 0)
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    return np.divide(scaled, norm, out=np.full_like(safe, np.nan), where=norm > 0)


def radial_normal(xyz):
    return -unit(xyz)


def cartesian_normal(xyz):
    return np.broadcast_to(np.array([0.0, 0.0, 1.0]), xyz.shape)


def _evaluate_model(model, xyz):
    speed, gradient, support = model(xyz)
    speed = np.asarray(speed, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    support = np.asarray(support)
    if speed.shape != xyz.shape[:-1] or gradient.shape != xyz.shape:
        raise ValueError("Model must return one speed and Cartesian gradient per point")
    if support.shape != speed.shape or support.dtype != np.dtype(bool):
        raise ValueError("Model support must be one Boolean value per point")
    live = support & (speed > 0) & np.isfinite(speed)
    live &= np.isfinite(gradient).all(axis=-1)
    return speed, gradient, live


def trace_depth(model, starts, tangents, depths, *, inward=radial_normal, step=2.5):
    """RK4 ray characteristics, parameterized by increasing physical depth.

    model(xyz) returns speed, Cartesian gradient of speed and a support mask.
    Start and tangent arrays are shape (ray,3). Any ray that exits support or
    turns is invalid until the end; an invalid ray is never extrapolated.
    """
    xyz = np.asarray(starts, dtype=float)
    direction = np.asarray(tangents, dtype=float)
    z = np.asarray(depths, dtype=float)
    if (
        xyz.ndim != 2
        or xyz.shape[-1] != 3
        or direction.shape != xyz.shape
        or z.ndim != 1
        or len(z) == 0
        or z[0] < 0.0
        or not np.all(np.diff(z) > 0.0)
        or not np.isfinite(z).all()
        or not np.isfinite(step)
        or step <= 0.0
    ):
        raise ValueError("Expected finite rays and monotonically increasing depths")
    x = xyz.copy()
    t = unit(direction)
    time = np.zeros(len(x))
    poses = np.full((len(x), len(z), 3), np.nan)
    dirs = np.full_like(poses, np.nan)
    travel = np.full((len(x), len(z)), np.nan)
    valid = np.zeros_like(travel, dtype=bool)

    def deriv(q, w):
        w = unit(w)
        finite = np.isfinite(q).all(axis=1)
        speed = np.zeros(len(q))
        gradient = np.zeros_like(q)
        inside = np.zeros(len(q), dtype=bool)
        if finite.any():
            speed[finite], gradient[finite], inside[finite] = _evaluate_model(
                model, q[finite]
            )
        projection = np.einsum("ij,ij->i", inward(q), w)
        live = (
            np.asarray(inside, dtype=bool)
            & (projection > 1.0e-6)
            & (speed > 0.0)
            & np.isfinite(speed)
            & np.isfinite(gradient).all(axis=1)
            & np.isfinite(w).all(axis=1)
        )
        u = np.where(live[:, None], w, 0.0)
        c = np.where(live, speed, 1.0) * np.where(live, projection, 1.0)
        g = np.where(live[:, None], gradient, 0.0)
        curvature = (u * np.einsum("ij,ij->i", u, g)[:, None] - g) / c[:, None]
        slope = u / np.where(live, projection, 1.0)[:, None]
        return slope, curvature, np.where(live, 1.0 / c, 0.0), live

    prev = 0.0
    alive = np.isfinite(x).all(axis=1) & np.isfinite(t).all(axis=1)
    for k, target in enumerate(z):
        delta = float(target - prev)
        n = max(1, int(np.ceil(delta / step)))
        h = delta / n
        for _ in range(n):
            i = np.flatnonzero(alive)
            if not len(i):
                break
            q, w = x[i], t[i]
            a, b, c, m = deriv(q, w)
            d, e, f, n1 = deriv(q + h * a / 2.0, w + h * b / 2.0)
            g, j, l, n2 = deriv(q + h * d / 2.0, w + h * e / 2.0)
            r, s, v, n3 = deriv(q + h * g, w + h * j)
            alive[i] = m & n1 & n2 & n3
            x[i] = q + h * (a + 2 * d + 2 * g + r) / 6.0
            t[i] = unit(w + h * (b + 2 * e + 2 * j + s) / 6.0)
            time[i] += h * (c + 2 * f + 2 * l + v) / 6.0
        i = np.flatnonzero(alive)
        poses[i, k] = x[i]
        dirs[i, k] = t[i]
        travel[i, k] = time[i]
        valid[i, k] = True
        prev = float(target)
    return Rays(poses, dirs, travel, valid)


def surface_basis(lat, lon):
    """East, north and outward radial basis from geocentric coordinates."""
    lat, lon = np.broadcast_arrays(lat, lon)
    lat = np.where(np.isfinite(lat), lat, np.nan)
    lon = np.where(np.isfinite(lon), lon, np.nan)
    sinlat, coslat = np.sin(lat), np.cos(lat)
    sinlon, coslon = np.sin(lon), np.cos(lon)
    eastern = np.stack((-sinlon, coslon, np.zeros_like(lon)), axis=-1)
    northern = np.stack((-sinlat * coslon, -sinlat * sinlon, coslat), axis=-1)
    radial = np.stack((coslat * coslon, coslat * sinlon, sinlat), axis=-1)
    return eastern, northern, radial


def launch(lat, lon, radius, slowness, model):
    """Launch down (reverse propagation) from the prescribed outgoing p_E,p_N."""
    east, north, radial = surface_basis(lat, lon)
    radius = np.asarray(radius, dtype=float)
    slowness = np.asarray(slowness, dtype=float)
    if (
        radial.ndim != 2
        or radius.shape != radial.shape[:-1]
        or slowness.shape != (len(radius), 2)
    ):
        raise ValueError("Expected one radius and east/north slowness per receiver")
    positions = (radius > 0) & np.isfinite(radius)
    positions &= np.isfinite(radial).all(axis=-1) & np.isfinite(slowness).all(axis=-1)
    start = np.full_like(radial, np.nan)
    start[positions] = radius[positions, None] * radial[positions]
    tangent = np.full_like(radial, np.nan)
    if positions.any():
        velocity, _, support = _evaluate_model(model, start[positions])
        rows = np.flatnonzero(positions)[support]
        horizontal = velocity[support, None] * (
            slowness[rows, 0, None] * east[rows] + slowness[rows, 1, None] * north[rows]
        )
        square = 1.0 - np.einsum("ij,ij->i", horizontal, horizontal)
        down = square > 1.0e-12
        tangent[rows[down]] = (
            -horizontal[down] - np.sqrt(square[down, None]) * radial[rows[down]]
        )
    return start, tangent


def receiver_bundle(
    model, lat, lon, radius, slowness, depths, du, *, step=2.5, inward=radial_normal
):
    """Center and four finite slowness-cell rays, ordered 0, E−, E+, N−, N+."""
    du = np.asarray(du, dtype=float)
    if du.shape != (2,) or not np.isfinite(du).all() or (du <= 0.0).any():
        raise ValueError("Expected independently known positive angular-cell steps")
    offsets = np.array(
        [
            [0.0, 0.0],
            [-du[0] / 2, 0.0],
            [du[0] / 2, 0.0],
            [0.0, -du[1] / 2],
            [0.0, du[1] / 2],
        ]
    )
    start, t = launch(
        np.repeat(lat, 5),
        np.repeat(lon, 5),
        np.repeat(radius, 5),
        (np.asarray(slowness)[:, None, :] + offsets).reshape(-1, 2),
        model,
    )
    rays = trace_depth(model, start, t, depths, step=step, inward=inward)
    shape = (len(lat), 5, len(depths))
    return Rays(
        rays.xyz.reshape(*shape, 3),
        rays.tangent.reshape(*shape, 3),
        rays.travel.reshape(shape),
        rays.valid.reshape(shape),
    )


def angular_weight(incident_slowness, receiver_slowness):
    """Physical solid-angle Jacobian of the scattering direction stencil.

    incident_slowness is the upgoing P gradient. receiver_slowness is the
    receiver-to-depth S gradient, with center and four stencil directions.
    """
    normal = unit(incident_slowness + receiver_slowness)
    delta_e = normal[:, 2] - normal[:, 1]
    delta_n = normal[:, 4] - normal[:, 3]
    return abs(np.einsum("rki,rki->rk", normal[:, 0], np.cross(delta_e, delta_n)))


@dataclass(frozen=True)
class ShearModes:
    """Two shear modes on a common traced path with fixed transported axes.

    speeds_km_s has shape (..., ndepth, 2), fast first. axes_enu has
    shape (..., 2, 3) or (2, 3) and contains the corresponding orthonormal
    receiver polarizations in beam east, north, up coordinates.
    """

    speeds_km_s: np.ndarray
    axes_enu: np.ndarray

    def _channels(self, xyz, outgoing):
        shape = xyz.shape[:-1]
        speed = np.asarray(self.speeds_km_s, dtype=float)
        axes = np.broadcast_to(np.asarray(self.axes_enu, dtype=float), (*shape[:-1], 2, 3))
        if speed.shape != (*shape, 2) or not np.isfinite(speed).all() or (speed <= 0).any():
            raise ValueError("Supply two positive finite S speeds at each ray node")
        if (speed[..., 0] < speed[..., 1]).any():
            raise ValueError("Expected fast then slow shear speed")
        if not np.allclose(axes @ axes.swapaxes(-1, -2), np.eye(2), atol=1e-8, rtol=0):
            raise ValueError("Receiver shear axes must be orthonormal")
        # The reference S time is already in the direct-P-referenced lag.
        residual = 1.0 / speed - np.linalg.norm(outgoing, axis=-1, keepdims=True)
        ds = np.linalg.norm(np.diff(xyz, axis=-2), axis=-1, keepdims=True)
        dt = 0.5 * ds * (residual[..., 1:, :] + residual[..., :-1, :])
        delays = np.zeros_like(speed)
        np.cumsum(dt, axis=-2, out=delays[..., 1:, :])
        if not np.isfinite(delays).all():
            raise ValueError("Nonfinite integrated S delay")
        polarizations = np.broadcast_to(axes.reshape(*shape[:-1], 1, 6), (*shape, 6))
        return delays, polarizations


def pack_traced_geometry(
    frame, xyz, lag, incident, outgoing, solid_angle, support, *, shear_modes=None
):
    """Build the native metadata field for migrate_component_traced.

    All inputs use surface-to-depth order. xyz, incident and outgoing use
    the given frame's Cartesian axes. Both slowness vectors point in the
    upgoing propagation direction. Lags use the receiver's direct-P clock,
    positions are kilometres and slowness is seconds per kilometre.
    Optional ShearModes integrates modal slowness differences along the
    common S ray. Supply physical path samples even through masked intervals
    because their lengths and speeds affect all deeper arrivals.
    Unsupported nodes need finite geometry and nonzero placeholder
    slownesses to preserve the structured ray path between supported nodes.
    """
    from pwmigpy.ccore.gclgrid import Cartesian_point, GCLvectorfield3d, load_numpy_data

    shape = (frame.n1, frame.n2, frame.n3)
    xyz, incident, outgoing = (
        np.asarray(a, dtype=float) for a in (xyz, incident, outgoing)
    )
    lag, solid_angle = (np.asarray(a, dtype=float) for a in (lag, solid_angle))
    support = np.asarray(support)
    xyz_shape = (*shape, 3)
    if any(x.shape != xyz_shape for x in (xyz, incident, outgoing)) or any(
        x.shape != shape for x in (lag, solid_angle, support)
    ):
        raise ValueError("Traced samples must be congruent with the native ray frame")
    if support.dtype != np.dtype(bool):
        raise TypeError("Traced support must use a Boolean array")
    if not all(
        np.isfinite(x).all() for x in (xyz, lag, incident, outgoing, solid_angle)
    ):
        raise ValueError("Traced fields require finite values and finite placeholders")
    if (solid_angle < 0.0).any() or any(
        np.any(np.linalg.norm(x, axis=-1) == 0.0) for x in (incident, outgoing)
    ):
        raise ValueError("Expected nonnegative angular weights and nonzero slownesses")
    extra = () if shear_modes is None else shear_modes._channels(xyz, outgoing)
    output = GCLvectorfield3d(frame, 17 if extra else 9)
    for i, j, k in np.ndindex(shape):
        point = Cartesian_point()
        point.x1, point.x2, point.x3 = map(float, xyz[i, j, k])
        output.set_coordinates(point, i, j, frame.n3 - 1 - k)
    output.compute_extents()
    arrays = np.concatenate(
        (
            lag[..., None],
            incident,
            outgoing,
            solid_angle[..., None],
            support[..., None],
            *extra,
        ),
        axis=-1,
    )
    load_numpy_data(output, np.ascontiguousarray(arrays[:, :, ::-1, :]))
    return output


def project_ray_aperture(stencil, numerator, exposure):
    """Migrate signed ray samples through their local aperture normal operator.

    Each row of the sparse stencil deposits a ray sample into image cells.
    Row sums carry the quadrature mass. Inputs are the native signed
    numerator (one or more columns) and matched exposure per sample.
    Return the stabilized numerator and exposure on the flattened grid.
    Partition by depth for large arrays, keeping all rays per slice.
    """
    from scipy.sparse import csr_matrix

    w = csr_matrix(stencil, dtype=float)
    n = np.asarray(numerator, dtype=float)
    d = np.asarray(exposure, dtype=float)
    if (
        d.shape != (w.shape[0],)
        or not d.size
        or n.ndim not in (1, 2)
        or n.shape[0] != len(d)
        or not all(np.isfinite(x).all() for x in (w.data, n, d))
        or (w.data < 0).any()
        or (d < 0).any()
        or np.any(n[d == 0] != 0)
    ):
        raise ValueError("Invalid aperture stencil, signed samples or exposure")
    mass = np.asarray(w.sum(axis=1)).ravel()
    illumination = w.T @ d
    gradient = w.T @ n.reshape(len(d), -1)
    image = np.divide(
        gradient, illumination[:, None], out=np.zeros_like(gradient),
        where=illumination[:, None] > 0,
    )
    # Predict a ray from its footprint, then apply the matched adjoint.
    # The two diagonal factors preserve a constant field at a clipped edge.
    density = np.divide(d, mass, out=np.zeros_like(d), where=mass > 0)
    projected = w.T @ (density[:, None] * (w @ image))
    return (projected[:, 0] if n.ndim == 1 else projected), illumination


def separate_directional_paths(numerators, exposures, rotations, *, damping, steps=20):
    """Jointly estimate geographic response and incident-frame interference.

    Arrays have shape (directions, geographic cells, samples). For each
    direction a sparse interpolation matrix maps a shared incident-frame
    grid onto the geographic grid. Inputs are matched migration numerators
    and exposure. Solve each depth independently, eliminating geographic
    amplitudes exactly and applying CG to the regularized path system.
    Damping is relative to the mean positive exposure at each depth.
    """
    from scipy.sparse import csr_matrix

    n, w = (np.asarray(x, dtype=float) for x in (numerators, exposures))
    ops = [csr_matrix(a, dtype=float) for a in rotations]
    if (
        n.ndim != 3 or n.shape != w.shape or min(n.shape) < 1
        or len(ops) != len(n) or len(ops) < 2
        or not np.isfinite(n).all() or not np.isfinite(w).all()
        or (w < 0).any() or (n[w == 0] != 0).any()
        or not np.isfinite(damping) or damping <= 0
        or not isinstance(steps, int) or steps <= 0
    ):
        raise ValueError("Invalid directional migration inputs or regularization")
    shape = (n.shape[1], ops[0].shape[1])
    for op in ops:
        if (op.shape != shape or not np.isfinite(op.data).all()
                or (op.data < 0).any() or not np.allclose(op.sum(axis=1), 1)):
            raise ValueError("Expected normalized incident-frame interpolation rows")
    total = w.sum(axis=0)
    ridge = damping * total.sum(axis=0) / np.maximum((w > 0).sum(axis=(0, 1)), 1)

    def average(x):
        return np.divide(x.sum(axis=0), total, out=np.zeros_like(total), where=total > 0)

    def adjoint(x):
        return sum(op.T @ row for op, row in zip(ops, x))

    def predict(x):
        return np.stack([op @ x for op in ops])

    residual = adjoint(n - w * average(n))
    path = np.zeros_like(residual)
    direction = residual.copy()
    power = np.sum(residual**2, axis=0)
    threshold = 1e-16 * power
    for _ in range(steps):
        live = power > threshold
        if not live.any():
            break
        y = w * predict(direction)
        action = adjoint(y - w * average(y)) + ridge * direction
        curvature = np.sum(action * direction, axis=0)
        alpha = np.divide(power, curvature, out=np.zeros_like(power), where=live)
        path += alpha * direction
        residual -= alpha * action
        updated = np.sum(residual**2, axis=0)
        direction *= np.divide(updated, power, out=np.zeros_like(power), where=live)
        direction += residual
        power = updated
    return average(n - w * predict(path)), path, total


def station_residual_image(aperture, profiles, pre_p, footprint, *, gain, fraction):
    """Project the station detail lost to a constant plane-wave aperture.

    Supply zero-residual beam weights (beams by stations), signed station
    profiles (stations by depth), and pre-P noise in the same amplitude
    units (stations by time). The sparse footprint maps C-order flattened
    station-depth samples to output voxels, one row per voxel. Gain converts
    station to normalized beam units. Return a flat correction and the
    estimated fraction of residual power above the pre-P level.
    """
    from scipy.sparse import csr_matrix

    a, g = (csr_matrix(v, dtype=float) for v in (aperture, footprint))
    x, noise = (np.asarray(v, dtype=float) for v in (profiles, pre_p))
    if (
        x.ndim != 2 or noise.ndim != 2 or not x.size or not noise.size
        or x.shape[0] != noise.shape[0] or a.shape[1] != x.shape[0]
        or g.shape[1] != x.size or not a.shape[0] or not g.shape[0]
        or not all(np.isfinite(v).all() for v in (x, noise, a.data, g.data))
        or (a.data < 0).any() or (g.data < 0).any()
        or not np.isfinite(gain) or not 0 <= fraction <= 1
    ):
        raise ValueError("Invalid station profiles, aperture or response scale")
    mass = np.asarray(a.sum(axis=1)).ravel()
    if (mass <= 0).any():
        raise ValueError("Every beam needs positive station support")
    a = a.multiply((1.0 / mass)[:, None]).tocsr()
    fold = np.asarray(a.sum(axis=0)).ravel()

    def residual(data):
        low = a.T @ (a @ data)
        return data - np.divide(
            low, fold[:, None], out=data.copy(), where=fold[:, None] > 0
        )

    detail = residual(x)
    power = np.mean(detail**2)
    reliability = max(0.0, 1.0 - np.mean(residual(noise)**2) / power) if power else 0.0
    weight = np.asarray(g.sum(axis=1)).ravel()
    correction = np.divide(
        g @ detail.ravel(), weight, out=np.zeros_like(weight), where=weight > 0
    )
    return fraction * gain * reliability * correction, reliability


def directional_detail_weights(detail, exposure, sectors, *, half_window):
    """Score each sector using only other sectors at the same conversion point.

    Detail is a signed, normalized station correction, not the beam image.
    The first axis indexes events, the last indexes native depth samples.
    Zero exposure indicates absent detail support. Pool events within a
    sector by exposure, then compare distinct sectors with equal votes.
    Returns one gate per sector in first-occurrence order. A zero gate
    retains the original beam. No vertical or lateral shifts are fitted.
    """
    from operator import index
    from scipy.ndimage import uniform_filter1d

    x = np.asarray(detail, dtype=float)
    w = np.asarray(exposure, dtype=float)
    sectors = list(sectors)
    radius = index(half_window)
    if (
        x.ndim < 2 or x.shape != w.shape or not x.size or len(sectors) != len(x)
        or radius < 0 or radius >= x.shape[-1]
        or not np.isfinite(w).all() or (w < 0).any()
        or not np.isfinite(x[w > 0]).all()
    ):
        raise ValueError("Invalid directional residuals, exposure or depth window")
    groups = {}
    for i, key in enumerate(sectors):
        groups.setdefault(key, []).append(i)
    if len(groups) < 3:
        raise ValueError("Station detail selection requires at least three sectors")

    means, live = [], []
    for ids in groups.values():
        mass = w[ids].sum(axis=0)
        value = (np.where(w[ids] > 0, x[ids], 0.0) * w[ids]).sum(axis=0)
        means.append(np.divide(value, mass, out=np.zeros_like(mass), where=mass > 0))
        live.append(mass > 0)

    def window(a):
        return uniform_filter1d(a, 2 * radius + 1, axis=-1, mode="constant")

    gates = {}
    for held, key in enumerate(groups):
        # Explicit omission avoids subtracting a large self term from a
        # nearly equal total. No two events from one sector form a pair.
        peers = [j for j in range(len(groups)) if j != held]
        count = sum(live[j].astype(int) for j in peers)
        total = sum(means[j] for j in peers)
        power = sum(means[j] ** 2 for j in peers)
        cross = window(np.where(count >= 2, total**2 - power, 0.0))
        bound = window((count - 1) * power)
        valid = (count >= 2) & (bound > 0)
        gate = np.divide(cross, bound, out=np.zeros_like(bound), where=valid)
        gates[key] = np.clip(gate, 0.0, 1.0)
    return gates
