"""Analytic and native-workflow tests for signed station-plane decomposition."""

import numpy as np
import pytest
from mspasspy.ccore.algorithms.basic import _TopMute
from mspasspy.ccore.seismic import Seismogram, SeismogramEnsemble, TimeReferenceType
from mspasspy.ccore.utility import AntelopePf, ErrorSeverity, MsPASSError

from pwmigpy.ccore.gclgrid import GCLscalarfield3d
from pwmigpy.ccore.pwmigcore import (
    DepthDependentAperture,
    RectangularSlownessGrid,
    migrate_component,
    pwstack_ensemble,
)
from pwmigpy.pwmig import station_plane
from pwmigpy.pwmig.pwstack import pwstack_ensemble_python
from pwmigpy.pwmig.station_plane import (
    _ridge_press_scores,
    _solve_spectra,
    decompose_station_aperture,
    select_station_plane_damping,
)
from test_native_beam_geometry import beams, ray_fixture, seismogram, slowness_matrix


def test_signed_solver_preserves_relative_phase(monkeypatch):
    monkeypatch.setattr(station_plane, "_WORKSPACE_BYTES", 1300)  # One bin per solve.
    frequencies = np.array([0, 0.2, 0.4])
    offsets = np.arange(4)[:, None] * 25
    delays = offsets @ [[0, 0.05]]
    truth = np.array([[-1j, 1 + 2j, -2], [2 - 3j, -1, 3 + 1j]])
    steering = np.exp(-2j * np.pi * frequencies[1] * delays)
    station = np.zeros((3, len(offsets), 3), complex)
    station[1] = steering @ truth
    actual = _solve_spectra(frequencies, delays, np.full(4, 0.25), station, 0.2)
    np.testing.assert_allclose(actual[1], truth / 1.2, atol=1e-13)
    assert not actual[[0, -1]].any()


def test_station_side_solver_shares_amplitude_across_duplicate_columns():
    frequencies = np.array([0, 0.2, 0.4])
    delays = np.array([[0, 0, 0], [0, 0, 2.5]])
    truth = np.array([1j, -1, -2 + 1j])
    station = np.zeros((3, 2, 3), complex)
    station[1] = truth
    actual = _solve_spectra(frequencies, delays, np.full(2, 0.5), station, 0.15)
    np.testing.assert_allclose(actual[1, :2], np.tile(truth / 2.15, (2, 1)), atol=1e-13)
    np.testing.assert_allclose(actual[1, 2], 0, atol=1e-13)


def _native_fixture(tmp_path):
    parameters = tmp_path / "aperture.pf"
    parameters.write_text(
        "fixed &Tbl{\n-5 100 200\n2 100 200\n}\n"
        "changing &Tbl{\n-5 90 200\n2 100 200\n}\n"
    )
    pf = AntelopePf(str(parameters))
    gather = SeismogramEnsemble()
    for key, value in dict(
        lat0=0.0, lon0=0.0, ux0=0.0, uy0=0.0, ix1=0, ix2=0, gridname="test"
    ).items():
        gather[key] = value
    trace = Seismogram(101)
    trace.tref, trace.dt, trace.t0 = TimeReferenceType.Relative, 0.1, -4.0
    trace["site_lat"], trace["site_lon"], trace["site_elev"] = 0.0, 0.0, 0.0
    time = trace.t0 + trace.dt * np.arange(trace.npts)
    values = np.sin(2 * np.pi * time) + 0.4
    np.asarray(trace.data)[:] = (values, -2 * values, 0.3 * values)
    trace.set_live()
    gather.member.append(trace)
    gather.set_live()
    grid = RectangularSlownessGrid("one", 0.0, 0.0, 0.01, 0.01, 1, 1)
    aperture = DepthDependentAperture(pf, "fixed")
    data_mute = _TopMute(-1.0, -0.5, "linear")
    stack_mute = _TopMute(0.25, 0.45, "cosine")
    args = (grid, data_mute, stack_mute, 1, 0.0, 2.0, aperture, 1.0, 100.0, False, "")
    return gather, args, stack_mute, aperture, DepthDependentAperture(pf, "changing")


def test_pwstack_station_plane_honors_native_clocks_and_mutes(tmp_path):
    gather, args, *_ = _native_fixture(tmp_path)
    raw = pwstack_ensemble_python(SeismogramEnsemble(gather), *args)
    solved = pwstack_ensemble_python(gather, *args, station_plane_damping=0.1)
    old = raw.member[0]
    new = solved.member[0]
    assert new["station_plane_damping"] == 0.1
    assert not solved.is_defined("residual_psf_aperture")
    assert not new.is_defined("residual_psf_aperture")
    assert (old.npts, old.dt, old.t0) == (new.npts, new.dt, new.t0)
    np.testing.assert_allclose(
        np.asarray(new.data), np.asarray(old.data) / 1.1, atol=1e-13
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        pwstack_ensemble_python(
            gather,
            *args,
            station_plane_damping=0.1,
            residual_psf_frequency_band=(0.1, 1.0)
        )


def test_native_export_requires_constant_aperture_and_aligned_clock(tmp_path):
    gather, args, mute, aperture, changing = _native_fixture(tmp_path)
    output = pwstack_ensemble(gather, *args, export_residual_psf_aperture=True)
    with pytest.raises(ValueError, match="time-invariant aperture"):
        decompose_station_aperture(gather, output, mute, changing, 0.1)
    output.member[0]["pwstack_support"] = "0 1"
    with pytest.raises(ValueError, match="complete beam support"):
        decompose_station_aperture(gather, output, mute, aperture, 0.1)
    output.member[0].erase("pwstack_support")
    gather.member[0].t0 += 0.05
    with pytest.raises(ValueError, match="common sample grid"):
        decompose_station_aperture(gather, output, mute, aperture, 0.1)


def test_native_migration_requires_matching_station_plane_mode():
    incident = np.array([0.048, -0.025])
    parent, _, _, vp, vs, control, timed = ray_fixture(incident, incident)
    slow = slowness_matrix(np.broadcast_to(incident, (5, 5, 2)))
    beam = seismogram(*incident, np.ones(2501))
    beam["station_plane_damping"] = 0.1

    def migrate():
        return migrate_component(
            beams(beam), parent, timed, slow, GCLscalarfield3d(), vp, vs, control
        )

    with pytest.raises(MsPASSError, match="match the preprocessing") as error:
        migrate()
    assert error.value.severity == ErrorSeverity.Invalid
    control["use_station_plane_decomposition"] = True
    result = migrate()
    assert result.nv == 6
    assert any(result.get_value(2, 2, k)[-1] > 0 for k in range(result.n3))
    control["use_residual_psf_weighting"] = True
    with pytest.raises(MsPASSError, match="mutually exclusive"):
        migrate()
    control["use_residual_psf_weighting"] = False
    beam.erase("station_plane_damping")
    with pytest.raises(MsPASSError, match="match the preprocessing"):
        migrate()


@pytest.mark.parametrize("nstation,nmodes", [(3, 5), (5, 3)])
def test_ridge_press_matches_explicit_station_leaveouts(nstation, nmodes):
    rng = np.random.default_rng(257)
    weights = np.arange(1, nstation + 1, dtype=float)
    weights /= weights.sum()
    root = np.sqrt(weights)[None, :, None]
    delay = rng.uniform(-4, 4, (nstation, nmodes))
    design = root * np.exp(-2j * np.pi * np.array([0.27, 0.53])[:, None, None] * delay)
    shape = (2, nstation, 3)
    target = root * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    ridges = [1e-12, 0.05, 1.25]
    expected = []
    for ridge in ridges:
        score = 0.0
        for station in range(nstation):
            keep = np.arange(nstation) != station
            train = design[:, keep]
            adjoint = train.swapaxes(1, 2).conj()
            if train.shape[1] < nmodes:
                penalty = ridge * np.eye(train.shape[1])
                model = adjoint @ np.linalg.solve(
                    train @ adjoint + penalty, target[:, keep]
                )
            else:
                penalty = ridge * np.eye(nmodes)
                model = np.linalg.solve(
                    adjoint @ train + penalty, adjoint @ target[:, keep]
                )
            residual = (
                target[:, station : station + 1]
                - design[:, station : station + 1] @ model
            )
            score += np.vdot(residual, residual).real
        expected.append(score)
    np.testing.assert_allclose(
        _ridge_press_scores(design, target, ridges), expected, rtol=1e-12
    )


def test_public_damping_selection_preserves_inputs_and_breaks_ties(tmp_path):
    gather, args, _, aperture, _ = _native_fixture(tmp_path)
    output = pwstack_ensemble(gather, *args, export_residual_psf_aperture=True)
    with pytest.raises(ValueError, match="at least two active stations"):
        select_station_plane_damping(gather, output, aperture, (0.1, 1.5))

    gather, args, _, aperture, _ = _native_fixture(tmp_path)
    other = Seismogram(gather.member[0])
    other["site_lon"] = 0.4
    gather.member.append(other)
    output = pwstack_ensemble(gather, *args, export_residual_psf_aperture=True)
    before = np.asarray(output.member[0].data).copy()
    samples = np.asarray(gather.member[0].data).copy()
    with pytest.raises(ValueError, match="No positive non-Nyquist"):
        select_station_plane_damping(gather, output, aperture, (0.0, 0.02))
    assert (
        select_station_plane_damping(gather, output, aperture, (0.1, 1.5), (0.5, 0.1))
        == 0.1
    )
    np.testing.assert_array_equal(output.member[0].data, before)
    np.testing.assert_array_equal(gather.member[0].data, samples)
    assert output.is_defined("residual_psf_aperture")
    assert not output.member[0].is_defined("station_plane_damping")
    for trace in gather.member:
        np.asarray(trace.data).fill(0.0)
    assert (
        select_station_plane_damping(gather, output, aperture, (0.1, 1.5), (0.5, 0.1))
        == 0.5
    )
