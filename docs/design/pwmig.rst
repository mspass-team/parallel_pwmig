pwmig
============
As the end of the chain this is the most uncertain design.   A key initial
design is if we retain the current structure and build an input file to
drive a single event imaging step or redesign pwmig as a reduce function.
A key point for the later that I'm not sure about is at what level the
imaging step is commutative - required by reduce.

A tentative thought about this program is that the initial step would be
to use the existing file structure to build the input to pwmig.   There
are two very good reasons for this:

#.  pwmig is the most complicated program of the group and the fewer
    changes the better.  That would also complicate the interfacing to
    python.
#.  The approach is known to be fast.  io time has always been a small fraction
    of the wall time for this program.

Perhaps a better reason is I think I have a solution for using this model
for pwmig.   Two things would be required besides getting pwmig to compile
within the mspass framework:

#. Write a python function that would assemble a scratch file using the
   existing file format.   The function would assemble the file from pieces
   written by pwstack into MongoDB.   This function would effectively be
   using the database to reorder the data and assemble it into the
   special file format.  This function would be parallel to write and rdd
   of scratch file names (maybe file handles).
#. A small driver function that would be driven by the rdd of file names
   (or file handles) and run a minor modification of the current pwmig
   program.  

Matched stack normalization
---------------------------

Set ``use_matched_stack_normalization true`` in the migration parameter file
to divide the migrated amplitudes by the sum of the weights used in their
numerator. The default continues to use the sum of solid angles. Matched
images store a sixth component. Each native ray sample contributes
``dOmega × GRT × beam_weight`` to that component before interpolation onto the
image grid. The same product scales the three migrated amplitudes. If a signed
ray kernel is supplied, ``dOmega`` already includes its energy and invalid
kernel or recording support contributes zero. Channels 3 and 4 still hold
the solid-angle and GRT diagnostics. The Python grid stacker uses channel 3
for its coverage cutoff and channel 5 for the amplitude normalization. Its
event-level weights still combine the resulting event images.

Residual-slowness weighting
----------------------------

Set ``use_residual_psf_weighting true`` in both the PW stack and migration
parameter files to estimate weights from the receiver geometry and the
observed plane-wave beams. In the PW stack parameters, set
``residual_psf_min_frequency_hz`` and ``residual_psf_max_frequency_hz`` to the
analyzed RF passband within Nyquist. The optional
``residual_psf_weight_floor`` defaults to 0.05. Migration with these weights
automatically uses matched stack normalization. If no weights are present,
rerun PW stack with the original receiver gathers.

For each pseudostation, the aperture calculation uses the same east and
north receiver offsets as the native moveout and averages the normalized
station coefficients over the shifted, recorded stack window. The aperture
therefore reflects station selection and the lag-dependent Gaussian aperture
and its taper. The model uses those effective coefficients across the
frequency band. It approximates changes in the point-spread function within
the waveform window and treats steering delays as continuous. It estimates
candidate plane-wave powers by fitting the observed beam periodograms to
the pairwise power response of that finite aperture, with a separate
receiver-noise term. The weight of each beam is the fitted fraction
consistent with direct power at its steering slowness, bounded below by the
positive floor. No preferred residual slowness or target depth enters the
fit. A coherent off-axis wave can receive full weight. Steering lanes that
are indistinguishable throughout the passband share their power evidence.

Native callers can request the effective aperture from
``pwstack_ensemble(..., export_residual_psf_aperture=True)`` and pass the
result to ``pwmigpy.pwmig.residual_psf.attach_residual_psf_weights`` with a
frequency-band pair and floor. Migration reads the resulting
``residual_psf_weight`` beam metadata. All live members must supply a weight in
``(0, 1]`` when the migration option is enabled.

Dataset restart and image compatibility
----------------------------------------

Dataset restart identifies completed event images by the output base field
name, the input PW stack data tag, and the migration weighting mode. Saved
volumes retain their event-specific database names and get unique file
names so two runs can use the same base name. Older volumes without run
provenance can be stacked as before. Restart reruns those events because
their input tag and weighting mode cannot be determined. Grid stacking
requires identical coordinate frames, node positions, and component counts.
When weighting mode is recorded on multiple inputs, it must agree across
those inputs.

Signed station-plane decomposition
-----------------------------------

A positive ``station_plane_damping`` in the PW stack parameter file opts into
a signed three-component decomposition of the receiver gather. The native
input mute and rotation run first. At each Fourier frequency the solver
fits all candidate residual waves jointly to the station samples, using the
finite aperture's actual receiver coordinates and weights. It retains the
complete real-signal spectrum. The ridge penalty is relative to the unit
aperture weight. If two steering columns are identical, their coefficients
share the supported amplitude. The solver neither divides by aperture gain
nor uses a depth, signal calibration, or preferred residual as a prior.

For example, use a constant Gaussian aperture and a ridge coefficient of
``0.05`` in the PW stack parameter file::

    use_fresnel_aperture false
    depth_dependent_aperture &Tbl{
        -25 100 200
        120 100 200
    }
    station_plane_damping 0.05
    use_residual_psf_weighting false

Choose a beam window fully covered by every retained station after allowing
for the largest steering delay in both directions. The station traces must
share a relative clock and the native aperture weights must be constant
throughout that window. The solver zero-pads based on the record length and
the maximum modeled moveout, then returns samples on the native beam clock
and applies the native stack mute. Finite support and the ridge penalty
limit resolution, especially for nearby steering columns and at long
periods. Strong damping reduces amplitudes. The method rejects apertures
with gaps, lag-dependent weights, incompatible clocks, or spectral systems
too large to fit within its per-aperture memory limits. The example damping
is an input setting and can be selected for the receiver geometry and noise.

Set ``use_station_plane_decomposition true`` and
``use_residual_psf_weighting false`` in the corresponding migration
parameters. Station-plane migration always uses matched normalization and
requires beams marked by the decomposer. Dataset outputs record
``pwmig_weighting_mode = station_plane`` to distinguish them from scalar
PSF or ordinary matched runs.

Native callers can run the same production step after their native PW
stack call::

    from pwmigpy.ccore.pwmigcore import pwstack_ensemble
    from pwmigpy.pwmig.station_plane import decompose_station_aperture

    beams = pwstack_ensemble(
        stations, slowness_grid, data_mute, stack_mute, fold_cutoff,
        start, end, aperture, aperture_taper_length, centroid_cutoff,
        False, "", export_residual_psf_aperture=True,
    )
    decompose_station_aperture(stations, beams, stack_mute, aperture, damping=0.05)

The first call mutes and rotates the station input in place. The second
replaces the beam samples in place, clears temporary aperture exports, and
records the damping on each beam.

To choose damping from station prediction error, run the opt-in selector
after exporting the aperture and before replacing the beam samples::

    from pwmigpy.pwmig.station_plane import select_station_plane_damping

    damping = select_station_plane_damping(stations, beams, aperture, measured_band_hz)
    decompose_station_aperture(stations, beams, stack_mute, aperture, damping)

Set ``measured_band_hz`` to the frequency limits of the observed signal band.
The selector compares positive damping candidates by the weighted signed
prediction error at each held-out station, retaining the aperture weights
for the training stations. At least two active stations and one positive,
non-Nyquist Fourier bin in the unpadded station record are required. Tied
candidates use the larger damping. The chosen scalar applies to the entire
decomposition spectrum.
