"""Weighting controls shared by migration drivers and dataset provenance."""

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
    if station:
        return "station_plane"
    if psf:
        return "residual_psf"
    return "matched" if matched else "solid_angle"
