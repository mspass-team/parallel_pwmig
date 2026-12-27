"""Sample a traced incident P lattice on outgoing S rays."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError


@dataclass(frozen=True)
class PsPhase:
    """Total lag, upgoing incident slowness and valid sample mask."""

    lag_s: np.ndarray
    incident_slowness_xyz_s_km: np.ndarray
    supported: np.ndarray


@dataclass(frozen=True)
class _Layer:
    mesh: Delaunay
    vertices: np.ndarray
    adjacent: np.ndarray
    samples: np.ndarray

    def sample(self, xy):
        out = np.full((len(xy), 4), np.nan)
        simplex = self.mesh.find_simplex(xy)
        select = np.flatnonzero(simplex >= 0)
        select = select[self.adjacent[simplex[select]]]
        simplex = simplex[select]
        transform = self.mesh.transform[simplex]
        u = np.einsum("nij,nj->ni", transform[:, :2], xy[select] - transform[:, 2])
        weights = np.column_stack((u, 1.0 - u.sum(axis=1)))
        out[select] = np.einsum(
            "ni,nij->nj", weights, self.samples[self.vertices[simplex]]
        )
        return out


class IncidentPhase:
    """Interpolate P phase and gradients only in supported neighboring ray tubes."""

    def __init__(self, rays, samples, depths_km, lattice_shape, *, lateral_axes):
        xyz = np.asarray(rays.xyz, dtype=float)
        valid = np.asarray(rays.valid, dtype=bool)
        samples = np.asarray(samples, dtype=float)
        depths = np.asarray(depths_km, dtype=float)
        shape = tuple(lattice_shape)
        axes = np.asarray(lateral_axes, dtype=float)
        if (
            len(shape) != 2
            or min(shape) < 2
            or depths.ndim != 1
            or len(depths) < 2
            or not np.isfinite(depths).all()
            or not np.all(np.diff(depths) > 0)
            or xyz.shape != (np.prod(shape), len(depths), 3)
            or valid.shape != xyz.shape[:-1]
            or samples.shape != (*valid.shape, 4)
        ):
            raise ValueError(
                "Expected the rectangular P ray lattice and increasing depths"
            )
        if axes.shape != (2, 3) or not np.allclose(
            axes @ axes.T, np.eye(2), atol=1e-10
        ):
            raise ValueError(
                "lateral_axes must be two orthonormal Cartesian directions"
            )
        self.depths = depths
        self.axes = axes
        self.layers = []
        for k in range(len(depths)):
            live = np.flatnonzero(
                valid[:, k]
                & np.isfinite(xyz[:, k]).all(axis=1)
                & np.isfinite(samples[:, k]).all(axis=1)
            )
            try:
                mesh = Delaunay(xyz[live, k] @ axes.T) if len(live) >= 3 else None
            except QhullError:
                mesh = None
            if mesh is None:
                self.layers.append(None)
                continue
            vertices = live[mesh.simplices]
            labels = np.array(np.unravel_index(vertices, shape))
            adjacent = (np.ptp(labels, axis=-1) <= 1).all(axis=0)
            self.layers.append(_Layer(mesh, vertices, adjacent, samples[:, k]))

    def sample(self, xyz, depth_km):
        """Return [P time, upgoing slowness X/Y/Z]; unavailable values are NaN."""
        points = np.asarray(xyz, dtype=float)
        if points.shape[-1:] != (3,):
            raise ValueError("Expected Cartesian points with a final length-3 axis")
        shape = points.shape[:-1]
        z = np.broadcast_to(np.asarray(depth_km, dtype=float), shape).ravel().copy()
        points = points.reshape(-1, 3)
        out = np.full((len(points), 4), np.nan)
        # Absorb frame roundoff at the top and bottom without extrapolating.
        for endpoint in self.depths[[0, -1]]:
            z[np.abs(z - endpoint) <= 1e-7] = endpoint
        index = np.searchsorted(self.depths, z, side="right") - 1
        finite = np.isfinite(points).all(axis=1) & np.isfinite(z)
        selected = finite & (index >= 0) & (z <= self.depths[-1])
        for k in np.unique(index[selected]):
            layer = self.layers[k]
            if layer is None:
                continue
            use = np.flatnonzero(selected & (index == k))
            xy = points[use] @ self.axes.T
            top = layer.sample(xy)
            exact = z[use] == self.depths[k]
            out[use[exact]] = top[exact]
            if k + 1 < len(self.layers) and self.layers[k + 1] is not None:
                fraction = (z[use] - self.depths[k]) / (
                    self.depths[k + 1] - self.depths[k]
                )
                lower = self.layers[k + 1].sample(xy[~exact])
                f = fraction[~exact, None]
                out[use[~exact]] = (1.0 - f) * top[~exact] + f * lower
        return out.reshape(*shape, 4)

    def ps_phase(
        self, xyz, depth_km, s_time_s, receiver_p_phase_s, *, s_supported=True
    ):
        """Combine interpolated P phase with S travel and the receiver P datum.

        xyz is shaped (..., depth, 3). Supply one receiver P clock per
        leading index, and broadcastable S travel and support along depths.
        """
        if np.ndim(xyz) < 2:
            raise ValueError("Expected at least one S ray depth axis")
        p = self.sample(xyz, depth_km)
        datum = np.broadcast_to(receiver_p_phase_s, p.shape[:-2])[..., None]
        lag = p[..., 0] + np.asarray(s_time_s, dtype=float) - datum
        valid = (
            np.isfinite(p).all(axis=-1)
            & np.isfinite(lag)
            & np.asarray(s_supported, dtype=bool)
        )
        return PsPhase(
            np.where(valid, lag, np.nan),
            np.where(valid[..., None], p[..., 1:], np.nan),
            valid,
        )
