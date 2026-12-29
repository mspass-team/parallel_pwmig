# Migration on independently traced rays

For each residual-slowness grid ID, supply an outgoing S-ray lattice
and the incident P phase evaluated along it. The signed RF lag in seconds is
`T_S(x → r) + T_P(x) − T_P(r)`. Supply the total lag with the same
direct-P datum used by the input RFs. Evaluate the model and wavefront
for the event and residual component being migrated.

Use the usual receiver ray grid as the coordinate frame and match its
lateral indexing and surface receiver points. Lay out independently
traced arrays as `(n1, n2, ndepth)`, from receiver to deepest point.
Coordinates and both upgoing slowness vectors have a final length-3
Cartesian axis in the receiver grid frame, in kilometres
and seconds per kilometre, respectively. Supply outgoing S-ray
solid-angle quadrature weights and mark nodes only where both phases
and the quadrature are supported. The optional
`pwmigpy.pwmig.raytrace.receiver_bundle` helper traces the central
outgoing characteristic and four neighboring directions for this
quadrature using a callable speed and Cartesian gradient model.

```python
from pwmigpy.pwmig.pwmig import migrate_event
from pwmigpy.pwmig.raytrace import pack_traced_geometry

# One tuple per gridid in this event's query. The independently traced
# quantities use receiver_grid's lateral indexing.
fields = {
    gridid: pack_traced_geometry(
        receiver_grid, xyz, lag, p_up, s_up, solid_angle, support
    )
    for gridid, (receiver_grid, xyz, lag, p_up, s_up, solid_angle, support)
    in traced_components.items()
}
image = migrate_event(
    mspass_client, dbname, sid, pf, output_image_name,
    receiver_timing=True, traced_geometry=fields,
)
```

Use the existing receiver-timing reference setup. Its native grid
provides the baseline event construction. The supplied field determines
the RF sample lag, ray polarization and location used in native
deposition. Serial and Dask event migration share this implementation.
For an existing component, use
`migrate_component_traced(ensemble, parent, timed, slowness, us, vp, vs,
control, field)` with the usual receiver-timed inputs and packed field.
A total traced lag already includes the differential propagation delay.
A signed `RayKernel` may project or whiten the response around that lag.
Set `delay_s=0.0` at every depth knot. The same requirement applies to
kernels stored on the beams. For example, pass
`ray_kernel=RayKernel([-0.25, -1.0, 0.25], dt=beam_dt)` to
`migrate_event` for a signed three-tap response.
Unsupported nodes carry zero illumination. Compare results over
common supported locations when models differ in coverage.

## Interference estimation in the scattering frame

Set `transverse_guard_km 85.0` in the migration parameter file to try the
example below. Zero disables it. The migration driver automatically requests
matched normalization and includes the guard length in the restart identity.
Use beams with both observed shear components. A radial-only reconstruction
cannot provide an independent transverse control.

For each residual slowness, the native operator projects the recorded
displacement into the local scattering frame. In the isotropic single
P-to-S conversion model the predicted displacement lies in the scattering
plane. Out-of-plane energy can indicate interference. Dipping, anisotropic
or multiply scattered structures can also generate transverse arrivals, so
the operator preserves the signed vector and avoids fitting the candidate
arrival itself.

Before spatial interpolation, partition the rays into physical depth
blocks of length g, starting at zero. For each output block, exclude that
block and its immediate neighbours. On supported samples in the remaining
blocks compute each ray's mean squared T and R amplitudes after division by
the matched denominator. Let B be the upper median R power across eligible
rays of this slowness. Multiply each signed numerator and its matched
denominator by B / (B + mean(T²)). This is a regularized inverse-variance
proxy. A ray with no training samples or a zero reference scale keeps unit
weight. Geometric coverage is unchanged. Choose g large enough to keep the
pulse out of the training samples. Depth samples need not be independent.

### Elastic controls

The paired replay used the same group-sparse SH and SV receiver functions,
free-surface transformation, traced paths, aperture PSF and 3,942 beams
across four USArray layouts. It compared the same native migration with
the guard disabled and with g = 85 km. No interface picks entered migration.
The table gives RMS errors in km and the dimensionless amplitude gain
before and after enabling the guard.

| Solver | Depth | Noisy peak | Noisy flat peak | Independent-noise relief | Relief gain |
| --- | --- | --- | --- | --- | --- |
| DGRtm | 410 | 7.63 → 6.67 | 8.47 → 7.75 | 11.98 → 10.19 | 0.77 → 0.80 |
| SPECFEM3D | 410 | 7.41 → 6.50 | 8.46 → 7.67 | 11.60 → 9.73 | 0.77 → 0.80 |
| DGRtm | 660 | 7.18 → 6.58 | 7.90 → 6.79 | 9.24 → 7.19 | 0.90 → 0.93 |
| SPECFEM3D | 660 | 6.84 → 6.68 | 7.91 → 6.98 | 9.31 → 7.16 | 0.90 → 0.93 |

Signed positive peaks were picked within 40 km of nominal depth only for
scoring. There were 141 and 143 common columns respectively with two or
more layouts throughout the ±85 km window. Relief subtracts a flat pick
with the opposite noise draw, then compares the difference with true
relief. Gain is its regression slope through zero. Both solvers share the
noise realizations. All 16 within-slowness permutations of the precision
profiles gave larger relief errors. These are exploratory controls on
correlated columns. Target-to-flank power contrast increased by only
0.10–0.31 dB. Transfer to field data and independent directions is untested.

## Polarization and finite aperture

With a positive guard, `preserve_polarized_shear true` uses the two
eigenvalues of the uncentred T/R second moment on the training blocks.
The median major power sets the reference scale and the minor power
replaces T power in the precision estimate. Single linear polarization
receives unit weight at any angle, including pure SH. This protects
polarized conversions and also passes polarized path interference.
Multiple overlapping conversions can produce nonzero minor power.
The option is off by default.

For explicit native ray deposits, apply a matched aperture projection
before combining events. Supply the actual sparse ray-to-cell stencil
(one row per ray sample, one column per output voxel), including taper.
Use the same physical depth order and coordinate frame for all inputs.
The vector components must already share a response convention.

```python
from pwmigpy.pwmig.raytrace import project_ray_aperture

# Flatten the live six-channel ray samples in stencil row order.
signed, mass = project_ray_aperture(W, samples[:, :3], samples[:, 5])
```

With stencil W, signed numerator N and matched exposure D, first form
m = (Wᵀ N)/(Wᵀ D). Predict each ray from its normalized footprint and
deposit again, returning Wᵀ diag(D / row_sum(W)) W m and Wᵀ D.
This operation preserves constant amplitudes and suppresses poorly
sampled lateral oscillations. It can broaden small structures. It does
not recover missing spatial frequencies. To use the projection inside `migrate_event`, pass
`aperture_stencil=make_stencil` and use in-memory matched accumulation.
The callable receives the residual grid ID, the native ray field and the
destination field. Return a sparse matrix with native rows and destination
columns flattened in C order. The driver accumulates the sparse normal matrix and raw sums across all
residual grids before applying the projection once. This requires local
sparse stencils to bound memory. Without the callback, GCL interpolation
remains in use.

### Independent-direction check

The tilt experiment used 32°, 144° and 280° incidence. The relief
experiment added 201°. The four USArray layouts are placed on a shared
synthetic model chart. Keep only columns with all directions throughout
the ±40 km picking interval. The table gives independent-noise relief
RMS in km for the previous 85 km guard, aperture projection with that
guard, and projection with polarization protection. Each entry lists
DGRtm / SPECFEM3D. The noise draws are shared across solvers.

| Model | Depth | Columns | Previous | Projected | Protected + projected |
| --- | --- | --- | --- | --- | --- |
| Tilt | 410 | 60 | 11.08 / 10.43 | 8.80 / 8.28 | 9.94 / 9.29 |
| Tilt | 660 | 83 | 8.74 / 8.53 | 6.54 / 6.24 | 6.26 / 5.94 |
| Relief | 410 | 36 | 11.34 / 10.92 | 7.89 / 7.21 | 8.34 / 7.86 |
| Relief | 660 | 59 | 4.61 / 4.49 | 3.44 / 3.37 | 3.83 / 3.72 |

Holding out each direction in turn and keeping its reference image
fixed, the combined method reduced mean peak disagreement by 0.38–0.87 km.
Lateral correlation did not consistently improve. For a separate diagnostic,
remove the spatial mean at each depth and predict the held-out image
from other directions with a 90 km Gaussian in either model coordinates
or coordinates rotated into each incident frame. In the clean relief
case the combined method gave model-frame cosines of 0.65–0.68 and
incident-frame cosines below zero. In the second noisy tilt draw at
660 km the incident frame predicted better. These tests measure
repeatability, not unique separation of path and receiver structure.

### Joint direction inversion and smoothing control

For matched in-memory event migrations, supply one dictionary of
`migrate_event` keyword arguments per direction. Provide one sparse
interpolation matrix per direction with unit row sums, mapping a common
incident-frame grid into the geographic grid. Each row corresponds to
one flattened horizontal (i, j) node. Use the same physical origin and
rotate the horizontal coordinates by the measured incoming azimuth.
The following call illustrates a trial damping, not a selected default.

```python
from pwmigpy.pwmig.pwmig import migrate_directions

result = migrate_directions(events, rotations, damping=1.0)
receiver, path = result["receiver"], result["path"]
```

For each depth fit the signed radial observation as a geographic image
plus a rotated path image. Eliminate the geographic image by its exact
exposure-weighted mean at each CG step. Penalize path energy relative
to mean positive exposure. Modes invariant under all rotations cannot
be uniquely attributed. The penalty assigns the common plane to the
receiver. Unsupported receiver samples have zero exposure. Dask runs
the migration tasks and the direction solve runs on the driver.

The four-direction replay used 90 km Gaussian interpolation of the
rotated coordinates and 20 steps. With each direction withheld, none
of the path penalties 0.1, 1 and 10 consistently reduced lateral waveform
prediction error below the matched Gaussian control. Keep the joint
solve experimental.

For a smoothing control, match the illumination-weighted second lateral
moment of the discrete aperture operator at each depth within 0.5%.
Smooth numerator and exposure separately. On the common four-direction
footprint, independent-noise relief RMS in km was:

| Solver | Depth | Native guard | Gaussian | Aperture |
| --- | --- | ---: | ---: | ---: |
| DGRtm | 410 | 11.34 | 7.83 | 7.89 |
| SPECFEM3D | 410 | 10.92 | 7.11 | 7.21 |
| DGRtm | 660 | 4.61 | 3.21 | 3.44 |
| SPECFEM3D | 660 | 4.49 | 3.15 | 3.37 |

This comparison uses the 85 km guard without polarization protection.
The lower error is consistent with smoothing. It provides no evidence
of improved short-wavelength resolution.

### Spatial transfer and parameter choice

For P-relative, layered USArray data, start with receiver timing,
`ps_phase_gradient=True`, GRT weights, matched normalization and the
ordinary GCL remap. Use a compatible incident model and the full observed
shear pair. Keep path separation, extra aperture projection, residual
power weighting and transverse guarding off for the amplitude reference.
This recommendation does not change historical defaults.

The resolution test used two actual 72-station layouts at 201° and 32°,
a 0.09 Hz source, flat controls and three new 3-D elastic models per
layout and solver. The 410 km cosine varied eastward and the 660 km
cosine northward. Both moved simultaneously. Each solver used its own
flat waveform. RF estimation used 0.045–0.220 Hz group-sparse processing.
The signed gain is the fitted in-phase coefficient of the rough-minus-flat
peak displacement divided by the injected amplitude. Only scoring uses
the prescribed wavenumbers. The fit includes both quadratures of both
orientations. The table averages DGRtm and SPECFEM3D, with 40 common
columns at 410 km and 62 at 660 km. Each cell gives d410 / d660.

| Wavelength, amplitude | Matched | Power PSF + guard | Add aperture projection | Equal-width Gaussian instead |
| --- | --- | --- | --- | --- |
| 300 km, 8 km | 0.20 / 0.23 | 0.13 / 0.12 | 0.09 / 0.06 | 0.06 / 0.06 |
| 600 km, 8 km | 0.84 / 0.79 | 0.88 / 0.69 | 0.73 / 0.59 | 0.64 / 0.58 |
| 600 km, 16 km | 0.88 / 0.82 | 0.93 / 0.75 | 0.82 / 0.66 | 0.76 / 0.65 |

Here the guard was 85 km and the power band 0.064–0.120 Hz. The 105 km
Gaussian beam width and 205 km cutoff were fixed. The projection and
Gaussian columns use the guarded inputs. The Gaussian matches the
illumination-weighted lateral second moment to within 0.5% at each depth.
The two independent matched maps have d410 correlations near zero even
at 600 km. A strong pooled Fourier coefficient alone is insufficient
evidence of reproducible relief. The 300 km model spans only six forward
mesh intervals per cycle. These are synthetic controls, not a field
resolution limit.

An 80 km beam width recovered slightly more short-wavelength amplitude
but increased noisy peak RMS in all four solver-depth comparisons on
the separate four-direction benchmark. Retain 105 km for that acquisition
and noise level. The 60 and 140 km trials could not retain all accepted
beams. No universal optimum follows from these trials.

### What the 300 km aperture removes

The earlier 0.69 d410 response was a raw velocity timing estimate.
The corresponding individual SV RF peak measurement gave 0.90. They
are different observables. Neither is a direct estimate of imaging loss.

For a paired test, keep the native 105 km Gaussian aperture geometry,
205 km cutoff, moveout, nine residual slownesses and migration grid.
In the nearest control only the largest-weight station contributes,
renormalized to unit mass. At d410, across 40 common columns, the
signed gain changed from 0.407 to 0.197 (DGRtm) and 0.363 to 0.203
(SPECFEM3D) when the original averaging was restored. On the smaller
26-column intersection with the zero-residual branch the average gains
over solvers were:

| Aperture | Zero residual only | All nine |
| --- | ---: | ---: |
| Nearest receiver | 0.336 | 0.343 |
| Gaussian | −0.007 | 0.199 |

The two effects interact. Nonzero residuals carry information that
the central average loses. A single percentage allocation of loss to
beamforming and migration would depend on the order of the controls.

### Experimental station residual

Use only for calibrated constant-aperture RFs. For row-normalized
zero-residual aperture A and direct station profiles X, the correction
uses X minus the normalized backprojection of AX. Apply the identical
operator to pre-P noise. The fraction of residual power above the noise
level scales the correction. A sparse footprint deposits the residual at
the conversion points before returning the matched event image.

Pass `station_detail=dict(aperture=A, profiles=X, pre_p=noise,
footprint=G, gain=g, fraction=0.5)` to in-memory `migrate_event`.
Use the actual station order and active support from pwstack. Each row
of G addresses one native output voxel and columns address flattened
station-by-depth samples. Use the same units and depth order for station
profiles and modeled beam response. The signed gain g maps SV profiles
into the normalized radial convention. No correction is added outside
the illuminated beam grid. Leave this option unset for production.

The test used direct layered SV times and a 45 km Gaussian deposition
truncated at 135 km. Gain came from a scalar fit of the central migrated
ray to the corresponding averaged profiles, without interface picks.
The pre-P window was −30 to −5 s. The comparison required support for
both directions, with 14 d410 and 29 d660 columns. Source-disjoint
USArray noise was added before P picking and group-sparse estimation.
The flat and rough picks used opposite noise draws. Mean relief RMS
in km across the two solvers and both draw assignments follows.

| Depth and input | Direct stations | Matched beams | With residual |
| --- | ---: | ---: | ---: |
| 410 clean | 4.60 | 4.98 | 3.97 |
| 410 noisy | 20.87 | 19.85 | 20.48 |
| 660 clean | 4.18 | 4.54 | 3.28 |
| 660 noisy | 15.96 | 12.19 | 11.53 |

The clean d410 signed gain rose from 0.19 to 0.60. With noise the
between-direction peak disagreement increased from 18.89 to 20.67 km.
Higher pooled gain does not establish independent spatial resolution.

### Select station residuals with independent illumination

For a common geographic tile, partition the events into non-overlapping
azimuth sectors. Each entry in `events` contains the keyword arguments
for a matched `migrate_event` call with the `station_detail` inputs above.
The events may use the existing Dask scheduler for their residual beams.
Use the same radial sign, amplitude convention and physical grid for
every event.

```python
from pwmigpy.pwmig.pwmig import migrate_directions

# Eight samples on either side for a 5 km grid. Keep validation data out.
out = migrate_directions(
    events, detail_sectors=sector_ids, detail_families=family_ids,
    detail_half_window=8,
)
image, exposure = out["receiver"], out["exposure"]
```

Within a sector, sum signed residuals with matched exposure at conversion
points covered by the station footprint. To score sector s, omit the
entire sector, including its exposure. For the remaining n illuminated
sectors let x be the sector mean residual. Over the local depth window,
sum the cross power `(sum x)^2 - sum(x^2)` and divide by the summed
bound `(n - 1) sum(x^2)`. The ratio, clipped to [0, 1], scales only the
original residual of s. Its sign and position are unchanged. Two other
sectors must cover the central voxel. With missing support or incoherent
peers the matched beam is retained. Negative pair correlations do not
reverse polarity. There is no target depth or peak alignment.

The driver rejects duplicate sources and families spanning sectors when
family IDs are supplied. Events in the same sector have one collective
vote. Without a path solve, the driver pools partial sums per sector and
reports the equally weighted mean over illuminated sectors. Its exposure
is the physical sum. Supplying rotations and damping instead passes the
selected contributions to the joint path inversion. For already migrated
tiles, `raytrace.directional_detail_weights` exposes the same sector gates.

**Validation.** A leave-one-sector-out gate is an internal estimator.
For independent testing, remove a whole validation sector and its source
families before computing any gate, then predict its unmodified beam from
the training stack. Repeat the full computation for each held-out sector.
Do not score a pooled stack against any of its own contributors.

### Receiver precision in pwstack

Optionally set the double metadata attribute `pwstack_station_precision`
on each input Seismogram before pwstack. The native operator defaults
missing values to 1 and accepts values from 1e-12 through 1. It applies
the factors after geometric aperture and centroid checks, before summing
the moveout-corrected samples. The denominator and exported aperture use
the same factors. Support, geometric taper and slowness remain unchanged.
Keep the resulting weights when computing station residuals.

For the noise experiment, P is the mean squared pre-P SV RF at each
station ending five seconds before P. Compute the median B once across
the entire event, before muting or dividing into pseudostations. Use
`max(0.15, B / (B + P))`, or unit factors when B is zero. This controls
the influence of noisy receivers without removing them from the aperture.
It cannot identify synchronous coda. Keep separate data tags for
precision-weighted and ordinary beams.

### Eight-direction and USArray validation

Two independent elastic solvers used the same fixed 3-D velocity and
density perturbations, excluded from the layered migration model. Each
of four real 72-station layouts was illuminated twice. The eight azimuths
were 32°, 70°, 107°, 144°, 201°, 241°, 281° and 336°. Both interfaces
had 300 km wavelength and 8 km peak relief, with orthogonal wavevectors.
Eighteen USArray noise donor earthquakes supplied disjoint groups across
directions. Each direction had one draw, shared between solvers and
between flat and rough models, added before P picking and RF estimation.
The two solver results are averaged descriptively.

The table gives absolute rough-surface peak RMS in km without flat
subtraction. The signed gain is the in-phase coefficient divided by
8 km. Each entry lists d410 / d660 on the same 135 / 128 columns.
The selector used ±40 km in depth and the original half-strength detail.

| Noisy input | Peak RMS (km) | Signed gain |
| --- | --- | --- |
| Matched beam | 9.867 / 7.575 | 0.112 / 0.374 |
| Add station detail | 9.747 / 7.467 | 0.238 / 0.543 |
| Select with other sectors | 9.867 / 7.574 | 0.113 / 0.375 |
| Pre-P receiver precision alone | 8.680 / 7.687 | 0.187 / 0.220 |

Without added noise, the selector raised signed gain from 0.144 / 0.309
to 0.330 / 0.512. With noise only four directions retained nonzero
pre-P reliability. The selector retained 1–4% of the residual RMS.
Leaving out one direction, or both directions on one layout, gave no
consistent improvement in lateral prediction over matched beams.
Neither clean amplitude nor pooled continuity demonstrates resolution.

On measured USArray data, 257 event-region packets had identical
control and precision exposure. The family-safe directional test used
244 packets from 137 earthquakes in eight regions. For each of 60
region-sector holdouts per depth, the excluded sector and its families
were absent from all training calculations. The reference was its
unmodified beam. Relative to the original matched beam, the regional
median change in held-out peak disagreement was +0.03 / +0.02 km with
selection and +0.05 / −0.27 km with receiver precision. Precision raised
target-to-flank contrast by 0.07 / 0.17 dB but did not consistently
improve lateral similarity. Keep both options off for the baseline.

## Split shear modes on a common S ray

For weak anisotropy with known shear polarizations, supply two modal
speeds along each outgoing ray and the corresponding receiver axes.
The axes are fixed in a parallel-transported basis along each ray.
Use the same ENU convention as the input beam. For an oblique ray
supply the full three-component transverse axes, including vertical motion.

```python
from pwmigpy.pwmig.raytrace import ShearModes, pack_traced_geometry

# speeds: (n1, n2, ndepth, 2) in km/s, fast then slow
# axes: (n1, n2, 2, 3), orthonormal receiver polarization vectors
fields[gridid] = pack_traced_geometry(
    receiver_grid, xyz, lag, p_up, s_up, solid_angle, support,
    shear_modes=ShearModes(speeds, axes),
)
```

Pass the fields to the same receiver-timed event migration shown above.
Keep the reference S speed in the original lag and outgoing slowness.
For each mode m, the additional sample delay in seconds is

```text
delta_m(x) = integral_receiver_to_x (1/v_m - |s_up|) ds
```

Integration uses the trapezoid rule along Cartesian ray segments, starting
at the receiver. Even a masked intermediate node needs physical coordinates
and speeds. At every trial lag t, including each nonzero signed kernel tap,
the native migration loop samples

```text
F F^T d(t + delta_fast) + S S^T d(t + delta_slow)
    + (I - F F^T - S S^T) d(t)
```

Here F and S are the fast and slow receiver axes. The third projection
retains the reference clock. All three lags must have data support.
Polarization transport and deposition follow this projection. Omitting
the modes preserves the original nine-channel geometry and sampling.

This approximation holds the P solution, S trajectory, geometrical
spreading and solid angle fixed. It does not model separate group paths,
mode coupling or rotating anisotropic layers. A single pair of axes can
be inadequate for layered splitting, as discussed by
[Silver and Savage (1994)](https://doi.org/10.1111/j.1365-246X.1994.tb04027.x).
Use velocities and polarizations constrained independently of the image.

## Geometry checks

The radial constant-speed control reproduces the ordinary migration
channels for a vertical path. Displacing a node changes where its
amplitude is deposited. A masked sample contributes zero amplitude
and zero illumination.

As a separate test, two clean DGRtm flat-model layouts supplied the
same local group-sparse RFs to spherical and planar migration. The
plane calculation uses the known incident slowness, the residual S
slowness and the smooth reference model of the elastic experiment.
It uses no target depth for projection. For the Great Lakes layout
(1,062 beams) the positive stack peaks moved from 400 and 645 km
to 405 and 655 km. For the Southeast layout (675 beams) they moved
from 405 and 650 km to 405 and 655 km. The residual error is one
5 km grid interval. This checks consistency of the propagation geometry
and cannot establish absolute accuracy in a different velocity model.

## Field check on held directions

The field comparison uses the same 20 Hz station-local group-sparse RFs
as the [fixed-path comparison](usarray_migration/README.md). Trace a
receiver-side P phase field and an S bundle for each residual slowness.
Compare the layered calculation with paths through US-SL-2014. Both use
the external geometry interface, so this step isolates the model change.
The standard corrected receiver-timed reference is included as a
control. Each depth sample goes to its traced location in the image.
The calculation is isotropic and single arrival. The solid angle is
angular quadrature. It does not include a full elastic spreading matrix.

The 53 regional event layouts comprise 48 direction tests plus eight
coverage pilots, with three layouts in both sets. Use only the 48
direction tests for the scores. Each of the eight regions has two
disjoint folds, each with three earthquake families spanning at least
two incident sectors. Require complete ±85 km support for every
contributing profile and at least 12 common columns per score.
In strict mode discard unsupported propagation. In the separate
background comparison taper the perturbation to zero over 100 km
inside the measured model boundary, then continue in IASP91. This
preserves more illumination and includes paths with substantial
background contributions.

[Paired measurements](usarray_migration/traced-effects.csv) give
within-region changes relative to layered tracing. The table reports
equal-sector medians on the intersection for each model separately.

| Model support | Depth | Regions | Contrast (dB) | Raw cosine | Lateral margin | Width (km) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strict | d410 | 8 | +0.098 | −0.028 | −0.047 | +0.754 |
| Strict | d660 | 6 | −0.087 | −0.024 | −0.022 | +0.400 |
| Background transition | d410 | 8 | −0.119 | −0.021 | −0.087 | +0.287 |
| Background transition | d660 | 8 | −0.010 | −0.007 | −0.029 | −0.382 |

At d410 the width criterion leaves six strict regions and seven
background-transition regions. At d660 all eligible regions also
qualify for the width comparison.

At d660 the strict calculation retains 297 of 605 complete reference
columns, including four in the Northeast and none in the Northwest.
The background transition retains 586, including 79 and 33 respectively.
The missing strict scores stay blank. Coverage improves with the
transition, but neither calculation consistently improves direction
agreement. The traced operator remains optional.

### Differential Ps phase weighting

With receiver-timed migration, pass `ps_phase_gradient=True` to
`migrate_event` or set the same key on the native migration control
with `use_grt_weights=True` and `stack_only=False`. This selects
the differential-phase GRT factor `|pP - pS|³ / (8π²)`, with both
slowness vectors defined in the upgoing direction. The angular
quadrature, sample lag and deposition grid remain the same for a
given ray geometry. The option applies to ordinary receiver-timed
and externally traced paths.

### Parallel transport of S polarization

Use `transport_s_polarization=True` with `traced_geometry` to rotate
the receiver east, north and up basis along the traced outgoing S
directions before projecting into the local transverse, SV and
longitudinal scattering basis. Each step uses the minimum rotation
between successive supported tangents. Unsupported nodes contribute
zero. Across an internal gap the transport uses the shortest rotation
between the available endpoints, which can miss torsion inside the gap.
The default retains the local meridian rotation. This ray approximation assumes isotropic propagation
and does not model mode coupling, elastic spreading or scattering by
unresolved structures. The lag, angular/GRT weights and support mask
use the same traced field in both modes.

## Which part of propagation changes the image?

The [plane-wave formulation](https://doi.org/10.1029/2001JB000216)
uses travel-time gradients with respect to the scattering point.
For `T_P(x) + T_S(x → r) − T_P(r)`, the derivative of the receiver leg
points opposite to propagation from the conversion point to the
receiver. With the two stored **upgoing** slownesses, the sum of the
travel-time gradients is therefore `pP − pS`. The older magnitude
calculation added both upgoing vectors. The ordinary angular stencil
already uses receiver-to-depth S tangents and needs no sign reversal.
This change corrects the gradient convention without introducing
geometrical spreading or a multipath approximation.

### Known-gradient and polarization controls

In an analytic three-dimensional model with affine speeds and nonzero
residual slowness, Cartesian finite differences of the Ps lag agreed with
the differential gradient within 5.2 × 10⁻¹⁰ s/km. Changing the
magnitude weight alone preserved polarity, sample time and solid angle.
The ratio of the two magnitude factors was 22.27 at the shallower test
point and 8.75 at the deeper point. The distinction cannot be absorbed
into a constant scale.

On the same nonmeridional paths, the original local rotations projected
0.154 and −0.200 of the two signed unit pulses onto the transverse
component. Parallel transport reduced absolute leakage below
4.4 × 10⁻¹³ and preserved signed radial amplitudes within 0.10%.
Four DGRtm flat/rough layouts retained the same 5 km median absolute
flat-model error. The changes in relief RMSE were at most 0.016 km.
Across nine measured layouts spanning the available sectors
(4,788 beams), median transverse/radial RMS changed from 0.343 to 0.281
at d410 and 0.404 to 0.311 at d660. These are projection diagnostics.
Real transverse energy can also be physical.

### Geometry and amplitude weighting on a common aperture

The 48 direction-test layouts use 41,688 beams in eight regions. All
conventional controls reproduce the archived radial numerators, angular
illumination and GRT fields exactly. The no-GRT control retains angular
quadrature. The [regional data](usarray_migration/traced-grt-effects.csv)
separate geometry changes at fixed weight from weight changes at fixed
geometry. The table gives median differences from conventional GRT
with identical feathered US-SL-2014 rays.

| Weight change | Depth | Contrast (dB) | Direction cosine | Lateral margin | Width (km) |
| --- | --- | ---: | ---: | ---: | ---: |
| Differential | d410 | +0.065 | −0.002 | +0.003 | +0.066 |
| Unit | d410 | +0.196 | +0.007 | +0.009 | −0.312 |
| Differential | d660 | +0.363 | −0.001 | +0.016 | −1.334 |
| Unit | d660 | +0.357 | −0.002 | −0.007 | +0.314 |

The d410 width statistic has seven eligible regions, the remaining
columns have eight. Both alternatives raise d660 contrast by a similar
amount. At fixed differential weight, switching from layered tracing
to the 3-D model with the background transition changes d660 contrast
by +0.017 dB and directional cosine by −0.006. With strict coverage the
changes are −0.230 dB and −0.023 in six regions. No single choice
consistently improves recovery of lateral structure.

![Great Lakes signed radial depth sections and crossing profiles](usarray_migration/great-lakes-grt.png)

**Great Lakes receiver functions, traced geometry and GRT weights.** Native east–west sections about 42.14° N, 88.28° W compare layered and feathered US-SL-2014 ray tracing with conventional generalized Radon transform (GRT) weights, followed by differential Ps phase-gradient weights and unit weights on the same US-SL-2014 tracing. All four arms use the identical default 20 Hz group-sparse RFs and 5,895 frozen beams across six registered layouts. Solid-angle weighting remains active in all arms. The full stack gives equal weight to illuminated sectors after within-sector migration normalization. The view retains the supported cut and one gray native grid column on each side. Gray cells fall outside common directional support, which requires three event families and two azimuth sectors in each fold throughout the ±85 km window. Eight native grid columns meet that requirement along the plotted cut at each horizon. The regional footprints have 94 eligible d410 columns and 86 eligible d660 columns.

Red and blue denote positive and negative radial amplitude. The first two arms share a common numerical color and profile scale. The differential and unit-weight arms use the separate factors shown below their respective panels. The horizontal rules mark nominal interface depths. The dotted vertical rule identifies the co-located profiles at the native node nearest the midpoint of the supported interval common to both depths. No phase alignment or peak registration was applied, and the true interfaces are unknown.

[Signed profile and section samples](usarray_migration/great-lakes-grt.csv)

### Independent check on the direct P datum

The 20 Hz inputs are referenced to individual catalog P picks.
Recover differential P arrival times by adding the signed L correlation
lag to the original pick epoch, subtracting the IASP91 arrival, then
removing the event mean. The template excludes the target receiver.
Use a 0.08–0.5 Hz measurement and a 0.12–0.8 Hz consistency check.
The prediction integrates the first-order P slowness perturbation from
a common lower boundary. The example uses a 660 km boundary and 3,276
paired station observations in 48 layouts. Layouts share earthquakes.

![Different time datums for direct P residuals](usarray_migration/independent-p.png)

Using the restored clock, the median layout RMS changed from 0.381 s
to 0.287 s, with improvement on 40 of 48 layouts. Reversing the
prediction gives 0.600 s. Applying the same correction to the residual
about the pick alone would increase RMS from 0.230 to 0.361 s.
The [layout measurements](usarray_migration/independent-p.csv)
use identical stations within each comparison. These results support
relative P timing in this cohort. They do not validate the S leg.

For a P-relative RF, preserve the receiver reference. In particular,
if ray tracing uses the 1-D surface P field, the missing boundary
term is the difference between the surface phase perturbation associated
with the incident ray through the conversion point and that at the
central receiver. Adding a single absolute pick residual to the whole
RF would double count timing already absorbed by the pick. A four-layout
phase-only check in the Great Lakes and Northern Rockies gave a
0.279–0.347 s RMS change at d660. Opposing-direction raw cosine rose
slightly in both pairs, while lateral cosine moved in opposite directions.
This check held ray tangents and angular weights fixed.

### Fixed-path check on the complete field set

A separate experiment uses ordinary receiver-timed rays throughout.
It holds the 20 Hz group-sparse RFs, sample times, angular quadrature,
polarities, masks and 189,907 beams fixed on all 257 regional layouts.
S polarization transport is off. All conventional results reproduce
the archived signed fields and illumination exactly. The
[paired changes](usarray_migration/ordinary-grt-effects.csv) use
all eight regions with equal sector weights on direction-matched columns.

| Weight change | Depth | Contrast (dB) | Direction cosine | Lateral margin | Width (km) |
| --- | --- | ---: | ---: | ---: | ---: |
| Differential | d410 | +0.075 | −0.006 | −0.012 | −0.038 |
| Unit | d410 | +0.033 | +0.001 | −0.003 | +0.340 |
| Differential | d660 | +0.193 | −0.033 | −0.024 | −0.132 |
| Unit | d660 | +0.326 | −0.028 | −0.005 | +1.087 |

Differential weighting raises d660 contrast in seven regions. The
lateral margin falls in seven. For both weight changes at both depths,
the median paired peak shift and median change in absolute distance
to the nominal depth are zero on the 5 km grid. Actual interface depths
remain unknown. Keep the clock, geometry, transport and magnitude weight
as separate controls when interpreting the sections above.

### Measured direct-P phase

The optional `phase_screen` helpers prepare traced P boundaries from a
screen fitted to measured direct-P residuals. Fit the station residuals
on `surface_xy_km` coordinates and use the same reference center at
incident ray labels and receiver positions. Positive residuals indicate
late arrivals. `apply_direct_p_screen` adds these residuals to the
receiver phase and projects their horizontal derivatives into launch
slowness. `trace_incident_phase` returns the upgoing P phase and
gradient for interpolation at conversion points. Use the same corrected
clock at the receiver when constructing total Ps lags. A common phase
constant cancels. Keep the S beam clocks and residual slowness labels
fixed. Exclude points outside screen or velocity support. The
[measurement and interpolation example](incident_phase.md) shows how
to fit the residual field, apply it to the P lattice and construct
the geometry for native traced migration.
