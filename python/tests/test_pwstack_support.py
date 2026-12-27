"""Native stacking keeps only the shifted samples that contribute."""

import numpy as np

from mspasspy.ccore.algorithms.basic import _TopMute
from mspasspy.ccore.seismic import Seismogram, SeismogramEnsemble, TimeReferenceType
from mspasspy.ccore.utility import AntelopePf

from pwmigpy.pwmig.residual_psf import attach_residual_psf_weights
from pwmigpy.ccore.pwmigcore import (
    DepthDependentAperture,
    RectangularSlownessGrid,
    pwstack_ensemble,
)


def test_pwstack_normalizes_only_available_shifted_samples(tmp_path):
    pf = tmp_path / "weights.pf"
    pf.write_text("aperture &Tbl{\n-1 100 20\n0 100 20\n1 100 200\n9 100 200\n}\n")
    aperture = DepthDependentAperture(AntelopePf(str(pf)), "aperture")
    shifts = RectangularSlownessGrid("residual", -0.01, 0.0, 0.02, 1.0, 2, 1)
    mute = _TopMute(-100.0, -99.0, "linear")

    def stack(rows, *, export=False):
        gather = SeismogramEnsemble()
        for key, value in dict(
            lat0=0.0,
            lon0=0.0,
            ux0=0.0,
            uy0=0.0,
            ix1=0,
            ix2=0,
            gridname="test",
            pwstack_support="stale",
        ).items():
            gather[key] = value
        for t0, lon, length, bias, live in rows:
            tr = Seismogram(length)
            tr.tref = TimeReferenceType.Relative
            tr.dt, tr.t0 = 1.0, t0
            tr["site_lat"], tr["site_lon"], tr["site_elev"] = 0.0, lon, 0.0
            signed = bias + np.arange(length)
            np.asarray(tr.data)[:] = np.vstack((signed, -2 * signed, 0.5 * signed))
            if live:
                tr.set_live()
            gather.member.append(tr)
        gather.set_live()
        return pwstack_ensemble(
            gather, shifts, mute, mute, 1, 0.0, 6.0, aperture, 2.0, 200.0, False, "",
            export_residual_psf_aperture=export,
        )

    rows = [
        (0.0, 0.0, 2, 10.0, True),
        (-0.25, 1.0, 4, 30.0, True),
        (0.49, -1.0, 2, 50.0, True),
        (-9.0, 0.0, 1, 90.0, True),
        (0.0, 0.0, 7, 1e6, False),
    ]
    result = stack(rows)
    assert result.live and len(result.member) == 2
    # At t=1 the outer-station taper is zero. At t=2 the positive
    # moveout lane overlaps equal-weight samples 33 and 50.
    for beam, samples, support in zip(
        result.member,
        ([10, 11, 31, 32, 33, 0, 0], [10, 11, 41.5, 51, 0, 0, 0]),
        ("0 4", "0 3"),
        strict=True,
    ):
        first = np.asarray(samples)
        np.testing.assert_allclose(beam.data, [first, -2 * first, 0.5 * first], rtol=1e-14)
        assert (beam.t0, beam.dt, beam.npts) == (0.0, 1.0, 7)
        assert beam["pwstack_support"] == support

    measured = stack(rows, export=True)
    geometry = np.fromstring(measured["residual_psf_aperture"], sep=" ").reshape(-1, 2)
    assert geometry.shape == (len(rows), 2)
    for beam in measured.member:
        mass = np.fromstring(beam["residual_psf_aperture"], sep=" ")
        assert mass[0] > 0 and np.all(mass[-2:] == 0)
    attach_residual_psf_weights(measured, (0.1, 0.45), floor=0.07)
    assert not measured.is_defined("residual_psf_aperture")
    for old, beam in zip(result.member, measured.member, strict=True):
        np.testing.assert_array_equal(old.data, beam.data)
        assert not beam.is_defined("residual_psf_aperture")
        assert 0.07 <= beam["residual_psf_weight"] <= 1

    full = stack([(0.0, 0.0, 7, 17.0, True)])
    for beam in full.member:
        assert not beam.is_defined("pwstack_support")
        expected = 17.0 + np.arange(7)
        np.testing.assert_array_equal(
            beam.data, np.vstack((expected, -2 * expected, 0.5 * expected))
        )
    disjoint = stack([(20.0, 0.0, 4, 50.0, True)])
    assert disjoint.dead()
    assert all(d.dead() for d in disjoint.member)
    assert len(disjoint.member) == 2
