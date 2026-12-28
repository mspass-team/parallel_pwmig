"""Weighting controls shared by migration drivers and dataset provenance."""

import math

_WEIGHTING_KEYS = (
    "use_matched_stack_normalization",
    "use_residual_psf_weighting",
    "use_station_plane_decomposition",
)


def weighting_mode(control):
    """Return the selected migration weighting mode and reject conflicting modes."""
    matched, psf, station = (
        control.is_defined(key) and control.get_bool(key) for key in _WEIGHTING_KEYS
    )
    if psf and station:
        raise ValueError(
            "Station-plane decomposition and scalar PSF weighting are mutually exclusive"
        )
    mode = "station_plane" if station else "residual_psf" if psf else "matched"
    guard = (
        control.get_double("transverse_guard_km")
        if control.is_defined("transverse_guard_km")
        else 0.0
    )
    if not math.isfinite(guard) or guard < 0 or 0 < guard < 1:
        raise ValueError("transverse_guard_km must be zero or at least 1 km")
    if control.is_defined("preserve_polarized_shear") and control.get_bool(
        "preserve_polarized_shear"
    ):
        if not guard:
            raise ValueError("Polarization protection requires transverse_guard_km")
        return f"{mode}_polarized_{guard!r}km"
    if guard:
        return f"{mode}_transverse_{guard!r}km"
    return mode if matched or psf or station else "solid_angle"


def copy_weighting_controls(control, result):
    """Use identical migration options in serial and distributed execution."""
    weighting_mode(control)
    for key in _WEIGHTING_KEYS:
        result.put(key, control.is_defined(key) and control.get_bool(key))
    if control.is_defined("preserve_polarized_shear"):
        result.put("preserve_polarized_shear", control.get_bool("preserve_polarized_shear"))
    if control.is_defined("transverse_guard_km"):
        result.put("transverse_guard_km", control.get_double("transverse_guard_km"))
