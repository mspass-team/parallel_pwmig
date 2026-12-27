"""Per-event direct-P measurements and robust 2-D residual phase screens."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree


@dataclass(frozen=True)
class DirectPMeasurement:
    delay_s: np.ndarray
    correlation: np.ndarray
    snr: np.ndarray


def direct_p_residual(
    p_epoch,
    waveform_delay_s,
    layered_epoch,
    *,
    elevation_km=0.0,
    horizontal_slowness_s_km=0.0,
    surface_vp_km_s=5.8,
):
    """Return positive-late absolute arrivals minus prediction, in seconds.

    The layered reference is at zero elevation. Positive-up elevation uses
    the vertical slowness of the layered P wave at the surface.
    """
    p = np.asarray(horizontal_slowness_s_km, dtype=float)
    if not np.isfinite(surface_vp_km_s) or surface_vp_km_s <= 0.0:
        raise ValueError("Expected positive reference surface Vp in km/s")
    if np.any(np.isfinite(p) & ((p < 0.0) | (p >= 1.0 / surface_vp_km_s))):
        raise ValueError("Expected propagating horizontal slowness in s/km")
    q = np.sqrt(1.0 / surface_vp_km_s**2 - p * p)
    return (
        (np.asarray(p_epoch, dtype=float) - np.asarray(layered_epoch, dtype=float))
        + np.asarray(waveform_delay_s)
        - np.asarray(elevation_km) * q
    )


def measure_direct_p(waveforms, t0_s, dt_s, *, template_mask=None, band_hz=(0.08, 0.5)):
    """Measure positive-late shifts against signed templates excluding the target.

    Time starts are in seconds relative to the archive pick. A Boolean
    template mask withholds every excluded station from all templates.
    """
    from scipy.signal import butter, detrend, sosfiltfilt

    wave = np.asarray(waveforms, dtype=float)
    if (
        wave.ndim != 2
        or not np.isfinite(dt_s)
        or dt_s <= 0.0
        or not np.isfinite(wave).all()
    ):
        raise ValueError(
            "Expected finite station waveforms and positive sample interval"
        )
    t0 = np.broadcast_to(t0_s, (len(wave),))
    if (
        not np.isfinite(t0).all()
        or np.any(t0 > -36.0)
        or np.any(t0 + dt_s * (wave.shape[1] - 1) < 13.0)
    ):
        raise ValueError("Expected full pre-P and onset coverage")
    sos = butter(3, band_hz, btype="bandpass", fs=1 / dt_s, output="sos")
    y = sosfiltfilt(sos, detrend(wave, axis=-1), axis=-1)
    t = t0[:, None] + dt_s * np.arange(y.shape[1])

    def samples(times):
        return np.stack(
            [np.interp(times, clock, row) for clock, row in zip(t, y, strict=True)]
        )

    radius = int(round(4.0 / dt_s))
    if radius < 1:
        raise ValueError("Sample interval is too coarse")
    onset = -3.0 + dt_s * np.arange(int(round(12.0 / dt_s)))
    noise = samples(-36.0 + dt_s * np.arange(int(round(24.0 / dt_s))))
    search = samples(onset[0] + dt_s * (np.arange(len(onset) + 2 * radius) - radius))
    base = samples(onset)
    noise_rms = np.sqrt(np.mean(noise**2, axis=1))
    snr = np.sqrt(np.mean(base**2, axis=1)) / np.maximum(noise_rms, 1.0e-30)
    lag = np.full(len(y), np.nan)
    cc = lag.copy()
    opposite = lag.copy()
    eligible = snr >= 3.0
    peer = (
        eligible
        if template_mask is None
        else eligible & np.asarray(template_mask, dtype=bool)
    )
    if peer.shape != (len(y),):
        raise ValueError("Expected one template mask per station")
    # Unit RMS, signed samplewise median, excluding the measured station.
    normalized = base / np.maximum(np.linalg.norm(base, axis=1)[:, None], 1.0e-30)
    windows = np.lib.stride_tricks.sliding_window_view(search, base.shape[1], axis=1)
    for i in np.flatnonzero(eligible):
        peers = peer.copy()
        peers[i] = False
        if peers.sum() < 6:
            continue
        template = np.median(normalized[peers], axis=0)
        template -= template.mean()
        slices = windows[i] - windows[i].mean(axis=-1, keepdims=True)
        rho = (slices @ template) / np.maximum(
            np.linalg.norm(slices, axis=-1) * np.linalg.norm(template), 1.0e-30
        )
        j = np.argmax(rho)
        cc[i], opposite[i] = rho[j], -np.min(rho)
        if j in (0, len(rho) - 1) or rho[j] < 0.65 or rho[j] <= opposite[i] + 0.05:
            continue
        left, mid, right = rho[j - 1 : j + 2]
        sub = (
            0.5 * (left - right) / (left - 2 * mid + right)
            if left + right < 2 * mid
            else 0.0
        )
        lag[i] = (j + sub - radius) * dt_s
    return DirectPMeasurement(lag, cc, snr)


@dataclass(frozen=True)
class PhasePrediction:
    phase_s: np.ndarray
    slowness_s_km: np.ndarray
    uncertainty_s: np.ndarray
    supported: np.ndarray
    measured_support: np.ndarray


def _kernel(query, knots, scale):
    offsets = (query[:, None, :] - knots) / scale
    return offsets, np.exp(-0.5 * np.sum(offsets * offsets, axis=-1))


@dataclass(frozen=True)
class PhaseScreen:
    """Numeric event fit, serializable for Dask and other process schedulers."""

    station_xy_km: np.ndarray
    coefficients: np.ndarray
    weights: np.ndarray
    center_km: np.ndarray
    scale_km: float
    residual_scatter_s: float
    offset_s: float
    continuation: str = "strict"

    def predict(self, xy_km):
        """Predict residual arrival phase and its east/north derivative.

        The uncertainty proxy reflects robust station scatter and local
        sampling, and excludes shared model and absolute datum uncertainty.
        Local support requires positions inside the receiver hull with
        at least two receivers within scale_km, including the station
        itself when querying a measured position. Strict mode returns
        missing estimates outside that support.
        Kriging predictions remain finite there and decay toward the
        reference phase and gradient away from the measured stations.
        """
        query = np.asarray(xy_km, dtype=float)
        if query.shape[-1:] != (2,):
            raise ValueError("Expected east/north coordinates in km")
        shape = query.shape[:-1]
        flat = query.reshape(-1, 2)
        finite = np.isfinite(flat).all(axis=1)
        safe = np.where(finite[:, None], flat, self.center_km)
        d, k = _kernel(safe, self.station_xy_km, self.scale_km)
        radial, linear = self.coefficients[:-2], self.coefficients[-2:]
        if self.continuation == "strict":
            _, k0 = _kernel(self.center_km[None, :], self.station_xy_km, self.scale_km)
            phase = (safe - self.center_km) @ linear + (k - k0) @ radial
        else:
            phase = k @ radial
        gradient = linear - np.einsum("ij,ijk,j->ik", k, d, radial) / self.scale_km
        inside = Delaunay(self.station_xy_km).find_simplex(safe) >= 0
        dist = cKDTree(self.station_xy_km).query(safe, k=2)[0][:, 1]
        measured = finite & inside & (dist <= self.scale_km)
        live = measured if self.continuation == "strict" else finite
        local = k * self.weights
        effective = local.sum(axis=1) ** 2 / np.maximum(
            np.sum(local**2, axis=1), 1.0e-30
        )
        uncertainty = self.residual_scatter_s * np.sqrt(
            1.0 + 1.0 / np.maximum(effective, 1.0)
        )
        return PhasePrediction(
            np.where(live, phase, np.nan).reshape(shape),
            np.where(live[:, None], gradient, np.nan).reshape(*shape, 2),
            np.where(measured, uncertainty, np.nan).reshape(shape),
            live.reshape(shape),
            measured.reshape(shape),
        )


def fit_phase_screen(
    xy_km,
    residual_s,
    *,
    weights=None,
    scale_km=120.0,
    center_km=None,
    continuation="strict",
):
    """Fit one event’s smooth phase with robust station weighting.

    Input arrays belong to one event in a shared east/north chart in km.
    Missing observations and zero weights exclude stations. Strict mode
    uses an affine trend and centers at center_km. Kriging uses a constant
    trend and a Gaussian correction that tends to zero at infinity.
    offset_s stores the fitted absolute datum, at the center for strict
    support and at infinity for kriging. Only use it for absolute-delay
    diagnostics with the same pick convention and reference model.
    Gaussian continuation outside the measured aperture is model-based.
    The measured_support mask identifies local measurement coverage in
    either mode. Uncertainty is a local scatter proxy and is undefined
    outside measured support.
    """
    xy = np.asarray(xy_km, dtype=float)
    data = np.asarray(residual_s, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or data.shape != (len(xy),):
        raise ValueError("Expected (n,2) coordinates and n residual seconds")
    w = np.ones(len(xy)) if weights is None else np.asarray(weights, dtype=float)
    if (
        w.shape != data.shape
        or np.any(w < 0)
        or not np.isfinite(scale_km)
        or scale_km <= 0.0
    ):
        raise ValueError("Expected aligned nonnegative weights and a positive scale")
    if continuation not in ("strict", "kriging"):
        raise ValueError("Expected strict or kriging continuation")
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(data) & np.isfinite(w) & (w > 0.0)
    xy, data, w = xy[valid], data[valid], w[valid]
    if len(np.unique(xy, axis=0)) < 8:
        raise ValueError("At least eight distinct valid direct-P stations are required")
    try:
        Delaunay(xy)
    except QhullError as e:
        raise ValueError(
            "Direct-P stations do not span a two-dimensional aperture"
        ) from e
    center = (
        np.average(xy, axis=0, weights=w)
        if center_km is None
        else np.asarray(center_km, dtype=float)
    )
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("Expected one finite center coordinate pair")
    _, kernel = _kernel(xy, xy, scale_km)
    trend = np.ones((len(xy), 1))
    if continuation == "strict":
        trend = np.column_stack((trend, (xy - center) / scale_km))
    n_trend = trend.shape[1]
    w = w / w.max()
    robust = w.copy()
    for _ in range(5):
        fit_weights = robust
        block = np.block(
            [
                [kernel + np.diag(0.35 / fit_weights), trend],
                [trend.T, np.zeros((n_trend, n_trend))],
            ]
        )
        fit = np.linalg.solve(block, np.r_[data, np.zeros(n_trend)])
        errors = data - kernel @ fit[:-n_trend] - trend @ fit[-n_trend:]
        scatter = max(0.03, 1.4826 * np.median(abs(errors - np.median(errors))))
        robust = w * np.minimum(1.0, 1.5 * scatter / np.maximum(abs(errors), 1.0e-12))
    radial = fit[:-n_trend]
    offset = float(fit[-n_trend])
    linear = np.zeros(2)
    if continuation == "strict":
        linear = fit[-2:] / scale_km
        _, k0 = _kernel(center[None, :], xy, scale_km)
        offset += (k0 @ radial).item()
    coefficients = np.r_[radial, linear]
    return PhaseScreen(
        xy,
        coefficients,
        fit_weights,
        center,
        float(scale_km),
        float(scatter),
        offset,
        continuation,
    )
