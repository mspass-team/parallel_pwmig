import numpy as np
import pytest

from pwmigpy.pwmig.psf import fit_depth_psf


def test_depth_psf_recovers_signed_impulse_and_masks_unsupported_samples():
    z = np.linspace(350, 470, 41)
    candidates = np.arange(370.0, 451.0, 5.0)

    def response(depth):
        return (500 / z) ** 2 * np.exp(-0.5 * ((z - depth + 8.0) / 12.0) ** 2)

    truth = 413.0
    observed = -0.6 * response(truth)
    templates = np.array([response(d) for d in candidates])
    weights = np.ones_like(observed)
    weights[-1] = 0
    observed[-1] = np.nan
    templates[:, -1] = np.nan
    with pytest.raises(ValueError, match="Active samples"):
        fit_depth_psf(observed, templates, candidates)
    fit = fit_depth_psf(observed, templates, candidates, weights)
    assert fit.depth == pytest.approx(truth, abs=0.4)
    assert fit.amplitude == pytest.approx(-0.6, abs=0.012)
    assert fit.correlation < -0.999
