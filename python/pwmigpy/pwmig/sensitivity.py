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


class RayNoiseWhitening:
    """Stationary finite-support prewhitener for a signed RF beam.

    The supplied odd symmetric FIR taps define a precision metric
    W.T @ W. The same convolution is applied to the physical response
    and all recorded beam components. The real beam is cropped to its
    valid convolution interval; the response includes the full
    convolution with its zero extension. Neither operation uses cyclic
    convolution or assumes recorded samples beyond the beam.
    """

    def __init__(self, taps, dt):
        if np.iscomplexobj(taps) or np.iscomplexobj(dt):
            raise ValueError("whitening samples and dt must be real")
        self.dt = float(dt)
        taps = np.asarray(taps, dtype=float)
        if not (
            np.isfinite(self.dt)
            and self.dt > 0.0
            and taps.ndim == 1
            and taps.size % 2 == 1
            and np.isfinite(taps).all()
            and np.any(taps)
            and np.array_equal(taps, taps[::-1])
        ):
            raise ValueError(
                "whitening needs finite nonzero odd symmetric taps and positive dt"
            )
        self.taps = taps.copy()
        self.taps.flags.writeable = False

    @classmethod
    def from_pre_p(
        cls, noise, dt, *, half_width=16, shrinkage=0.1, reliable_band_hz=None
    ):
        """Estimate a regularized spectral factor from independent pre-P noise.

        Noise contains one time series or equally sampled independent
        rows in the processed RF beam's units, band and sample interval.
        Each row is demeaned, and its periodogram is averaged with the
        others. A positive shrinkage toward the pooled white variance
        controls spectral zeros before inverse-square-root factorization.
        Truncating that factor to the prescribed half width defines the
        finite precision model actually used by migration. If reliable_band_hz
        is supplied, only periodogram bins in that physical band enter
        the factor fit. It uses the independent window's true frequency
        resolution for smoothing and extends the nearest edge gain
        outside the band. A Hann taper limits truncation artifacts.
        """
        if np.iscomplexobj(noise) or np.iscomplexobj(dt):
            raise ValueError("pre-P noise and dt must be real")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("whitening needs a finite positive dt")
        samples = np.atleast_2d(np.asarray(noise, dtype=float))
        if (
            not isinstance(half_width, (int, np.integer))
            or half_width < 0
            or samples.ndim != 2
            or samples.shape[0] < 1
            or samples.shape[1] < 2 * half_width + 3
            or not np.isfinite(samples).all()
            or not 0.0 < shrinkage <= 1.0
        ):
            raise ValueError("invalid independent pre-P noise windows or shrinkage")
        centered = samples - samples.mean(axis=-1, keepdims=True)
        variance = np.mean(centered**2)
        if not np.isfinite(variance) or variance <= 0.0:
            raise ValueError("pre-P noise variance must be positive and finite")
        if shrinkage == 1.0 and reliable_band_hz is None:
            return cls([1.0 / np.sqrt(variance)], dt)
        n = samples.shape[-1]
        nfft = 1 << (2 * n - 1).bit_length()
        spectrum = np.fft.rfft(centered, n=nfft, axis=-1)
        power = np.mean(np.abs(spectrum) ** 2, axis=0) / n
        if reliable_band_hz is None:
            regularized = (1.0 - shrinkage) * power + shrinkage * variance
            precision_factor = 1.0 / np.sqrt(regularized)
        else:
            limits = np.asarray(reliable_band_hz)
            if (
                limits.shape != (2,)
                or not np.isrealobj(limits)
                or not np.isfinite(limits).all()
                or not 0.0 <= limits[0] < limits[1] <= 0.5 / dt
            ):
                raise ValueError(
                    "reliable_band_hz needs two ordered finite frequencies"
                )
            freq = np.fft.rfftfreq(nfft, dt)
            trusted = (freq >= limits[0]) & (freq <= limits[1])
            trusted_power = power[trusted]
            if trusted_power.size < 3:
                raise ValueError("the reliable band needs at least three spectral bins")
            radius = min(nfft // n, (trusted_power.size - 1) // 2)
            smoother = np.hanning(2 * radius + 3)[1:-1]
            smooth = np.convolve(
                np.pad(trusted_power, radius, mode="reflect"),
                smoother / smoother.sum(),
                mode="valid",
            )
            typical = np.median(smooth)
            if not np.isfinite(typical) or typical <= 0.0:
                raise ValueError("reliable band needs positive measured noise power")
            if shrinkage == 1.0:
                return cls([1.0 / np.sqrt(typical)], dt)
            gain = 1.0 / np.sqrt((1.0 - shrinkage) * smooth + shrinkage * typical)
            precision_factor = np.interp(freq, freq[trusted], gain)
        factor = np.fft.irfft(precision_factor, n=nfft)
        taps = factor[np.arange(-half_width, half_width + 1)]
        if reliable_band_hz is not None:
            taps *= np.hanning(taps.size)
        return cls((taps + taps[::-1]) * 0.5, dt)

    def _response(self, response):
        return np.apply_along_axis(np.convolve, -1, response, self.taps, "full")

    def _apply_to(self, beam):
        if self.taps.size == 1 and self.taps[0] == 1.0:
            return
        if beam.npts < self.taps.size:
            raise ValueError("beam is shorter than the whitening filter")
        data = np.apply_along_axis(
            np.convolve, -1, np.asarray(beam.data), self.taps, "valid"
        )
        if not np.isfinite(data).all():
            raise ValueError("whitening produced nonfinite beam samples")
        margin = (self.taps.size // 2) * beam.dt
        t0 = beam.t0 + margin
        end = beam.t0 + (beam.npts - 1) * beam.dt - margin
        support = None
        if beam.is_defined("pwstack_support"):
            spans = np.asarray(beam["pwstack_support"].split(), dtype=float)
            if not spans.size or spans.size % 2 or not np.isfinite(spans).all():
                raise ValueError("invalid pwstack_support intervals")
            spans = spans.reshape(-1, 2)
            if np.any(spans[:, 0] > spans[:, 1]) or np.any(
                spans[1:, 0] <= spans[:-1, 1]
            ):
                raise ValueError("unordered pwstack_support intervals")
            first = np.maximum(spans[:, 0] + margin, t0)
            last = np.minimum(spans[:, 1] - margin, end)
            support = np.column_stack((first, last))[first <= last]
            if not support.size:
                raise ValueError("whitening leaves no certified beam support")
        beam.set_npts(data.shape[-1])
        beam.t0 = t0
        np.asarray(beam.data)[:] = data
        if support is not None:
            beam["pwstack_support"] = " ".join(map(repr, support.ravel().tolist()))
        beam["pwmig_noise_whitened"] = True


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
    depth and gives zero illumination beyond the supplied range. If
    provided, a RayNoiseWhitening filters both the response and a copy of
    the beam (for ensemble migration) using the same precision factor.
    """

    def __init__(
        self, response, dt, depths_km=None, delay_s=0.0, *, gain=None, whitening=None
    ):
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
        if whitening is not None:
            if not isinstance(whitening, RayNoiseWhitening) or whitening.dt != self.dt:
                raise ValueError(
                    "whitening must be a RayNoiseWhitening with matching dt"
                )
            k = whitening._response(k)
            if not np.isfinite(k).all():
                raise ValueError("whitening produced a nonfinite response")
        self._whitening = whitening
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
    def from_injections(
        cls,
        plus,
        minus,
        perturbation,
        dt,
        *,
        depths_km=None,
        delay_s=0.0,
        whitening=None,
    ):
        """Calibrate the signed RF response per unit of physical disturbance.

        Supply matched +/- perturbation RFs on the same odd-length lag grid,
        centered at the model-predicted arrival rather than an observed
        extremum. Their difference removes the reference field. Positive
        values of the returned projection correspond to the specified
        positive injection convention. No unit-peak or sign normalization
        is applied.
        """
        if any(np.iscomplexobj(x) for x in (plus, minus, perturbation)):
            raise ValueError("RF injections and perturbation must be real")
        perturbation = float(perturbation)
        plus, minus = (np.asarray(x, dtype=float) for x in (plus, minus))
        if (
            perturbation <= 0.0
            or not np.isfinite(perturbation)
            or plus.shape != minus.shape
            or not np.isfinite(plus).all()
            or not np.isfinite(minus).all()
        ):
            raise ValueError(
                "injections need matching finite RFs and a positive physical step"
            )
        kernel = (0.5 * plus - 0.5 * minus) / perturbation
        return cls(kernel, dt, depths_km, delay_s, whitening=whitening)

    @classmethod
    def ricker(
        cls, peak_hz, dt, *, depths_km=None, delay_s=0.0, gain=None, whitening=None
    ):
        """Match a unit-peak Ricker pulse truncated at one period on each side."""
        dt, peak_hz = float(dt), float(peak_hz)
        if not (0 < dt < np.inf and 0 < peak_hz < 0.5 / dt):
            raise ValueError("Ricker peak must lie between zero and Nyquist")
        # The serialized table must fit in one BSON metadata document.
        if peak_hz * dt < 1.0 / (4 * 1024**2):
            raise ValueError("Ricker sample count exceeds the beam metadata size")
        half = int(np.ceil(1 / (peak_hz * dt)))
        a = (np.pi * peak_hz * dt * np.arange(-half, half + 1)) ** 2
        return cls(
            (1 - 2 * a) * np.exp(-a),
            dt,
            depths_km,
            delay_s,
            gain=gain,
            whitening=whitening,
        )

    def attach(self, beam):
        """Set the kernel in place on a P-relative MsPASS Seismogram and return it."""
        from pwmigpy.ccore import pwmigcore

        if getattr(pwmigcore, "RAY_KERNEL_VERSION", 0) < int(self._table[0]):
            raise RuntimeError("rebuild pwmigcore before using RayKernel")
        if not beam.time_is_relative() or beam.dt != self.dt:
            raise ValueError("kernel requires a relative beam clock with matching dt")
        if beam.is_defined("pwmig_noise_whitened"):
            raise ValueError("supply an unwhitened beam to RayKernel")
        if self._whitening is not None:
            self._whitening._apply_to(beam)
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
