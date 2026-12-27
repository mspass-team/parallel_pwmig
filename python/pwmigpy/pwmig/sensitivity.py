"""Signed, finite-duration sensitivity along the native P-to-S migration rays."""

import numpy as np


def ps_log_vs_sensitivity(p, vp, vs):
    """Return transmitted unit-displacement SV per unit lower-side d(log Vs).

    The reference interface has identical properties on both sides. Only
    the lower-side Vs is perturbed and Vp and density remain fixed. The
    horizontal slowness magnitude p and the velocities use reciprocal
    units (s/km and km/s, for example). Requires propagating P and SV.
    Displacement coordinates are along the incident slowness and down,
    with upgoing P=(vp*p, -vp*qP) and SV=(vs*qS, vs*p).
    """
    if any(np.iscomplexobj(x) for x in (p, vp, vs)):
        raise ValueError("slowness and velocities must be real")
    p, vp, vs = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (p, vp, vs)))
    if not all(np.isfinite(x).all() for x in (p, vp, vs)) or np.any(
        (p < 0) | (vs <= 0) | (vp <= vs) | (p * vp >= 1)
    ):
        raise ValueError(
            "Require finite physical velocities and subcritical slowness magnitude"
        )
    pp, ps = p * vp, p * vs
    root_p = np.sqrt((1 - pp) * (1 + pp))
    root_s = np.sqrt((1 - ps) * (1 + ps))
    # Equivalent to 2*vp*vs*p*(qP+p**2/qS), in dimensionless variables.
    return 2 * ps * (root_p + pp * ps / root_s)


class RayKernel:
    """Unit-scatterer beam response and additive differential time in seconds.

    A one-dimensional response is shared over depth. A matrix has one
    row per increasing depth knot. A signed ``gain`` vector scales a
    shared pulse at each depth without storing a dense response.
    Columns are equally spaced by ``dt``
    and centered on zero lag. The response must use the same polarity,
    sampling interval and shaping as the observed beam. Positive delay
    means that the predicted conversion arrives later.

    Omit depths for a constant kernel. Otherwise at least two knots are
    required. Migration interpolates coefficients and delays in physical
    depth and gives zero illumination beyond the supplied range.
    """

    def __init__(self, response, dt, depths_km=None, delay_s=0.0, *, gain=None):
        if any(np.iscomplexobj(a) for a in (response, dt, depths_km, delay_s, gain)):
            raise ValueError("ray kernel samples and coordinates must be real")
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("kernel dt must be positive and finite")
        z = np.asarray([0.0] if depths_km is None else depths_km, dtype=float)
        if (
            z.ndim != 1
            or (depths_km is not None and z.size < 2)
            or not np.isfinite(z).all()
            or np.any(np.diff(z) <= 0)
        ):
            raise ValueError("depths_km must be finite and strictly increasing")
        lag = np.asarray(delay_s, dtype=float)
        if lag.ndim == 0:
            lag = np.full(z.size, lag.item())
        if lag.shape != z.shape or not np.isfinite(lag).all():
            raise ValueError("delay_s must be finite and scalar or match depths_km")
        k = np.asarray(response, dtype=float)
        if (
            k.ndim not in (1, 2)
            or k.shape[-1] % 2 != 1
            or (k.ndim == 2 and k.shape[0] != z.size)
            or not np.isfinite(k).all()
        ):
            raise ValueError("response needs finite odd-length rows matching depths")
        # BSON string metadata travels with the beam through GridFS and Dask.
        # Formats 2 and 3 store one pulse and interpolate only delay and gain.
        if gain is not None:
            scale = np.asarray(gain, dtype=float)
            if k.ndim != 1 or scale.shape != z.shape or not np.isfinite(scale).all():
                raise ValueError(
                    "gain needs a shared pulse and one finite value per depth"
                )
            version = 3
            values = np.concatenate((k, np.column_stack((z, lag, scale)).ravel()))
        elif k.ndim == 1 and z.size > 1:
            version = 2
            values = np.concatenate((k, np.column_stack((z, lag)).ravel()))
        else:
            version = 1
            values = np.column_stack((z, lag, k.reshape(z.size, -1))).ravel()
        self._table = f"{version} {self.dt:.17g} {z.size} {k.shape[-1]} " + " ".join(
            map(repr, values.tolist())
        )

    @classmethod
    def ricker(cls, peak_hz, dt, *, depths_km=None, delay_s=0.0, gain=None):
        """Match a unit-peak Ricker pulse truncated at one period on each side."""
        dt, peak_hz = float(dt), float(peak_hz)
        if not (0 < dt < np.inf and 0 < peak_hz < 0.5 / dt):
            raise ValueError("Ricker peak must lie between zero and Nyquist")
        # The serialized table must fit in one BSON metadata document.
        if peak_hz * dt < 1.0 / (4 * 1024**2):
            raise ValueError("Ricker sample count exceeds the beam metadata size")
        half = int(np.ceil(1 / (peak_hz * dt)))
        a = (np.pi * peak_hz * dt * np.arange(-half, half + 1)) ** 2
        return cls((1 - 2 * a) * np.exp(-a), dt, depths_km, delay_s, gain=gain)

    def attach(self, beam):
        """Set the kernel in place on a P-relative MsPASS Seismogram and return it."""
        from pwmigpy.ccore import pwmigcore

        if getattr(pwmigcore, "RAY_KERNEL_VERSION", 0) < int(self._table[0]):
            raise RuntimeError("rebuild pwmigcore before using RayKernel")
        if not beam.time_is_relative() or beam.dt != self.dt:
            raise ValueError("kernel requires a relative beam clock with matching dt")
        beam["pwmig_ray_kernel"] = self._table
        return beam


def _apply_ray_kernel(ensemble, kernel):
    """Keep the observed input unmodified during repeated migration."""
    if kernel is None:
        return ensemble
    from mspasspy.ccore.seismic import SeismogramEnsemble

    result = SeismogramEnsemble(ensemble)
    for beam in result.member:
        if beam.live:
            item = kernel(beam) if callable(kernel) else kernel
            if not isinstance(item, RayKernel):
                raise TypeError("each live beam requires a RayKernel")
            item.attach(beam)
    return result
