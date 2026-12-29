# Direct PWMIG images of d410 and d660

## What changes from the original beam migration?

The first column retains the original bottom clock and incident-only
ray grid. The second uses receiver timing, residual S rays, corrected
polarization and matched beam normalization on traced planar paths.
The third adds aperture power weighting. Each column has its own printed
amplitude scale, fixed across solvers and depths.

![Beam migration at nominal depths](comparison/beams-rough-plan.png)

![Signed east–west sections and profiles](comparison/beams-rough-east-west.png)

To separate the polarity correction from peak picking, take the largest
**absolute** amplitude within ±40 km, retain its native sample depth
and compute RMS against the undulating model. Do not flip signs.
This diagnostic can still select a side lobe. Known-surface sign counts
are a separate test in the [signed measurements](comparison/measurements.csv).

| Solver | Depth | Original RMS (km) | Matched RMS (km) | Power PSF RMS (km) |
| --- | --- | ---: | ---: | ---: |
| DGRtm | 410 | 6.91 | 2.64 | 1.99 |
| SPECFEM3D | 410 | 6.37 | 2.87 | 2.09 |
| DGRtm | 660 | 11.01 | 3.98 | 2.68 |
| SPECFEM3D | 660 | 10.92 | 4.38 | 3.07 |

The archived clean model uses 139 / 143 common columns. It establishes
a timing and polarity improvement for this geometry. It does not establish
a universal PSF setting. See [the measured same-beam ablation](../usarray_migration/README.md)
and [the independent noise and smoothing controls](../traced_rays.md).

## Original master and seven migration operators

The [original master at b4f2ca3](https://github.com/mspass-team/parallel_pwmig/tree/b4f2ca3b8d4e51276f629a35a062c6642d900f37)
and the seven operators below use the same signed group-sparse receiver
functions within each solver and scene. Each elastic solver supplies 287
records from four USArray layouts, Great Lakes 201141 and 208672 and
Southeast 197902 and 207919. The display intersects all eight footprints
over the full ±85 km depth intervals. This leaves 139 columns at d410
and 143 at d660 on a 90 km horizontal chart with 5 km depth sampling.

![Signed amplitudes at fixed depths of 410 and 660 km for the undulating model](comparison/rough-plan.png)

![East–west signed sections and profiles through the marked intersections](comparison/rough-east-west.png)

![North–south signed sections and profiles through the same intersections](comparison/rough-north-south.png)

The maps sample the nominal depths even where the actual boundary has
moved. The sections show the prescribed depth in black. Both cuts meet at
E −270 km, N +180 km for d410 and E −90 km, N −270 km for d660.
The black curves are evaluation overlays. No peak alignment, sign change
or fitted depth shift enters the images. The two adjoints share one symmetric scale.
The printed scales stay fixed across depths, scenes and solvers. Use the
[native profile samples](comparison/vertical-profiles.csv) for amplitudes.

* **Original master** uses the native spherical rays, bottom-referenced
  clock and solid-angle normalization. The radial response at the prescribed
  undulating interfaces is negative in both solvers. Its largest positive
  d410 sample often lies at the edge of the search interval. That sample
  cannot be interpreted as the boundary depth.
* **Matched beam** uses receiver timing, planar traced geometry and the
  actual solid-angle and GRT weights in the denominator. **Power PSF**
  applies the aperture reliability to both sums. **Signed planes** fits
  the signed station plane amplitudes with a fixed 0.05 ridge.
* **Fresnel adjoint** and **Compensated adjoint** use the same individual
  records, 36 km grid, signed longitudinal pulses, angular support and
  Fresnel projection. The [compensated aperture](kirchhoff.md#compensating-a-finite-aperture)
  pairs an exponential excess-time taper with its temporal correction.
  **Sector stack** reduces the same compensated signed gradients and
  illumination by azimuth (32°, 144°, 201°, 280°). The projected weight
  sets its own amplitude scale. All four sectors support both plan
  slices. **Joint least squares** uses ten iterations with the original
  aperture.

The first two columns differ in geometry, timing and normalization.
The two adjoint columns isolate the aperture change. In the undulating
model, the sampled positive-peak depth RMSE at d410 / d660 changed from
6.58 / 3.50 to 3.48 / 2.75 km for DGRtm and from 6.85 / 3.22 to
3.31 / 2.61 km for SPECFEM3D.

Every current method gives a positive sample at the prescribed rough
boundary on the shared footprint in both solvers. The flat control has
one nonpositive d660 sample per solver in the power-PSF column.
The [signed peak diagnostics](comparison/measurements.csv) use the
native 5 km depth samples. The comparison uses clean synthetics and
does not measure robustness to field noise.

**Flat controls** use the same records, cuts, signed scales and footprint.
[Plan views](comparison/flat-plan.png) ·
[East–west sections](comparison/flat-east-west.png) ·
[North–south sections](comparison/flat-north-south.png)

[Separate the regional plane response from the signed residual](plane-resolution.md) using the same receiver aperture and incident sectors.

[Compare the operators on measured USArray data with disjoint incidence directions](kirchhoff.md#usarray-direction-check).

## Measured images on the original footprint

These plates compare the original master with four newer operators on
the same 20 Hz group-sparse receiver functions. The Great Lakes region
has 35 layouts and 2,458 receiver appearances. The Southeast has 37
layouts and 2,299 appearances. The two beam columns replay identical
accepted beams and use the same sector balance across events. The last
three columns start from the contributing station RFs.

![Measured amplitudes on the nominal d410 and d660 planes](comparison/measured-plan.png)

![Measured east–west sections and signed profiles](comparison/measured-east-west.png)

![Measured north–south sections and signed profiles](comparison/measured-north-south.png)

For each event, intersect the original valid trajectory and interpolation
support with corrected beam support and illumination in the station
operators. Accumulate only those contributions. The station gradients
and diagonal illumination are projected and mapped per event before this
intersection. A displayed voxel requires three event families and two
direction sectors. Gray cells have insufficient joint support. Complete
columns through the two ±85 km windows overlap at 165 locations in Great
Lakes and 105 in the Southeast. This restricted aperture differs from
the [eight-region score](kirchhoff.md#usarray-direction-check).

The cuts meet where coverage supports long profiles through both depth
ranges. The marked depths are nominal values. The images use no vertical
shift, gain fit or polarity correction. [Profile samples](comparison/measured-profiles.csv)
retain the unscaled amplitudes. The two sector columns use the same
single-shaper imaging condition and local illumination. Only the
[3-D differential time](kirchhoff.md#first-order-3-d-differential-timing)
changes in the last column.

## Other experiments

[Model and migrate signed station RFs with paired elastic Kirchhoff operators](kirchhoff.md).

[Check absolute phase, finite-aperture weighting and signed plane decomposition on refined flat and undulating models](aperture.md).

[Compare the original rays and four successive migration stages on the same USArray beams](../usarray_migration/README.md).

The colored sections below are slices of the signed radial image on the
three-dimensional migration grid. DGRtm and SPECFEM3D each simulated the
same 14 km depression of d410 and 16 km uplift of d660. The black curves
mark the prescribed interfaces. The right-hand profiles show the amplitudes
at the vertical dashed lines. The [map](#where-the-sections-cross) shows
the positions of both cuts.

## West to east along A–A′

![East–west signed radial images and depth profiles at the two crossings](gcl_ew.png)

## South to north along B–B′

![North–south signed radial images and depth profiles at the two crossings](gcl_ns.png)

All panels use the same signed scale. Red is positive and blue is negative
under the [native radial convention](../receiver_timed_polarity.md).
The curves in the two receiver-timed columns nearly coincide at the
crossings. Spatial support changes have a larger effect near the edges
of the illuminated array. There is no depth registration, sign flip,
per-trace normalization or fit to the known surface.

## Where the sections cross

![Known relief next to signed amplitude at fixed depths of 410 and 660 km](gcl_slices.png)

Only the first column is a depth change in kilometres. The other columns
show radial amplitude at exactly 410 or 660 km. Each row samples the same
volume as the corresponding row in the sections. A faint patch at a fixed
depth may mean that the main lobe moved above or below that slice.

For d410 the cuts cross near (−240, +160) km in east and north coordinates.
For d660 they cross near (+240, −160) km. Both follow the grid lines nearest
the prescribed centers. A–A′ samples 11 horizontal nodes and B–B′ samples
seven. The 41 native depth samples in each crossing profile agree exactly
between the two exports.

[Signed section samples](gcl_sections.csv) · [Plan-view samples](gcl_slices.csv) · [All direct-image measurements](gcl_scores.csv)

## What changed in the image

| Image | Ray geometry and timing | Accumulation |
|---|---|---|
| Original rays | [Original component migration](https://github.com/mspass-team/parallel_pwmig/tree/b4f2ca3b8d4e51276f629a35a062c6642d900f37), bottom clock | Original ray grid and interpolation |
| Residual S rays | [Corrected incident and scattered rays](https://github.com/mspass-team/parallel_pwmig/tree/183fe4fd88c341e5cc2f71b1bc579448fd79d1cd), receiver clock | Previous vector interpolation |
| Trilinear P and image sampling | Same S rays and receiver clock with [P time and tangent interpolated in the containing cell](https://github.com/mspass-team/parallel_pwmig/commit/522eb0931e202136dd7994895e454e675fc00c1a) | [Shifted station support](https://github.com/mspass-team/parallel_pwmig/commit/02bbbbd9c207d47b82c911176b9d2a4589387447) and [eight-corner image interpolation](https://github.com/mspass-team/parallel_pwmig/commit/2943db203e62a6560b4a44c73ce2d680a3eb8f9a) |

The first comparison changes polarization, geometric weighting, ray
paths and timing. The second checks P-time sampling, beam support and
spatial remapping together. The table counts positive radial amplitudes
at the prescribed interfaces. Each value comes from a linear interpolation
between native depth samples on the common aperture. The same mask
requires both incident directions throughout the displayed ±100 km
window for all configurations, including the flat control.

| Synthetic input | Original rays | Residual S rays | Trilinear P and image sampling |
|---|---:|---:|---:|
| DGRtm d410 | 0/83 | 83/83 | 83/83 |
| SPECFEM3D d410 | 0/83 | 83/83 | 83/83 |
| DGRtm d660 | 10/80 | 80/80 | 80/80 |
| SPECFEM3D d660 | 10/80 | 80/80 | 80/80 |

**Polarity and focusing are separate checks.** The change in sign comes
from the first comparison. With the corrected geometry, both solvers
already give a positive response at each prescribed interface. For d660
the strongest absolute sample within ±55 km of 660 km is positive at
all 80 nodes. With trilinear P and image sampling, its depth RMSE
changes from 4.62 to 4.56 km on DGRtm and remains 7.04 km on
SPECFEM3D to two decimal places. The change is smaller than one
depth sample.

At d410, a side lobe often wins the same absolute-peak search. With the
updated sampling the search reaches an edge at 33 of 83 DGRtm nodes
and 64 of 83 SPECFEM3D nodes. The true interface passes through a positive
lobe in both sections. A blind peak picker can still follow the wrong
lobe. The [score table](gcl_scores.csv) keeps every edge hit and its
depth error. It also gives the target-to-flank power ratio using ±25 km
around the prescribed surface and the mean of the two flank powers
45–85 km away. Side lobes and other phases contribute to both flanks.

## How the direct volumes were made

1. Use 195 receivers and northward and southward plane P waves with
   horizontal slowness 0.045 s/km. For each solver independently, form
   free-surface SV/L from the three-component velocities at 0.5 s
   sampling. Retain 0.064–0.120 Hz with the same flat-model stabilization
   for both interfaces. These inputs are synthetic and contain no added
   noise. The [source and model description](#synthetic-model-and-source) gives
   the elastic parameters and source clock.
2. Stack the same RFs on a 15 × 13 pseudostation chart with 80 km spacing,
   205 km aperture cutoff and nine residual slownesses separated by
   0.014 s/km. All 1,755 live beams per direction have identical samples
   across builds. The three incident-model pairs of P and S velocities
   are 8.50/4.65, 9.20/5.05 and 10.20/5.60 km/s.
3. Pass each group to `migrate_component` and accumulate each native field
   using `GCLvectorfield3d +=` on the same 0–800 km grid with 5 km spacing.
   The components carry weighted T, R and L, solid angle and GRT weight.
   Sum the two signed radial numerators and solid angles separately before
   dividing. Exclude unsupported samples. The direct images need neither
   an external spatial kernel nor any fitted flat reference displacement.
4. Map the native bottom-to-surface index to physical depth. Plot the
   samples at their original positions. The elastic domains are Cartesian
   and the migration geometry is spherical. Absolute peak errors reflect
   this difference as well as finite bandwidth, weighting and aperture.

For example, given two complete accumulated event fields on this same
grid, the following reproduces the two-direction support convention.

```python
import numpy as np
from pwmigpy.ccore.gclgrid import extract_data_array

north, south = (extract_data_array(f) for f in (north_field, south_field))
covered = (north[..., 3] > 0) & (south[..., 3] > 0)
radial = np.divide(
    north[..., 1] + south[..., 1],
    north[..., 3] + south[..., 3],
    out=np.full(covered.shape, np.nan),
    where=covered,
)
```

The [complete measurements](gcl_scores.csv) also include the bottom
clock on the bounded geometry and an ablation with unit GRT factor.
Removing GRT changes amplitude units. Widths use only positive interior
lobes with two half-height crossings in both corrected receiver-clock
images. Compare the corresponding sample counts alongside their medians.

## Output shaping and focus on the same spikes

![Output wavelets, signed sections and profiles with common amplitudes](gcl_shaping.png)

A separate experiment used three USArray station layouts and 216
SPECFEM3D records per model. Flat and undulating interfaces were
simulated without added observational noise. A pre-P interval from
−141 to −31 s supplied the solver noise estimate. We retained the
same group-sparse SV/L spike series for all five outputs within each
model. The three unrestricted Ricker pulses have equal zero-lag
amplitude. The two band-limited versions retain the amplitude loss
from restricting the pulse to 0.064–0.120 Hz. All five outputs use
the same beam geometry, native radial normalization and display scale.

| Horizon | Supported columns at the interface | Matched widths | 0.125 Hz FWHM | 0.250 Hz FWHM | Amplitude at 0.250 Hz relative to 0.125 Hz |
|---|---:|---:|---:|---:|---:|
| d410 | 7/11 | 7 | 31.2 km | 29.9 km | 22.2% |
| d660 | 7/11 | 6 | 31.9 km | 30.5 km | 21.5% |

Widths are medians over columns with two half-height crossings for
every pulse. The search uses ±35 km from the known surface. Amplitude
ratios are medians of paired magnitudes at the nearest native depth
sample to that surface. The background measure in the [table of
measurements](gcl_shaping.csv) is the RMS amplitude 45–85 km from it.
Gray cells lack coverage from at least one of the three layouts.
The nearest completely supported d410 profile is at E −80 km.
The d660 crossing at E +240 km is fully supported.

The higher peak frequency narrows the displayed lobe by less than
one 5 km sample and reduces the amplitude at the interface. Median
peaks remain 8.1–11.2 km shallow on the undulating model. This
experiment measures the effect of shaping a fixed spike sequence.
The resolving bandwidth needs independent waveform evidence.

## Irregular-array coverage on measured USArray data

An isolated [image-remapping comparison](https://github.com/mspass-team/parallel_pwmig/commit/2943db203e62a6560b4a44c73ce2d680a3eb8f9a)
held 1,143 measured station records fixed in 16
regional panels from 15 distinct earthquakes. A total of 1,141 records
contributed to 16,665 beams. These are 16 grids of 19 × 15 × 165 samples.
Counts include separate observations of the same geographic locations.
This comparison predates the P-time interpolation and shifted-station
changes. It isolates the image support fixes on the same beams.

| Window | Grid samples | Negative solid angle before | Negative solid angle after |
|---|---:|---:|---:|
| Great Lakes and Southeast | 752,400 | 40,935 | 0 |
| Within 85 km of d410 | 159,600 | 9,344 | 0 |
| Within 85 km of d660 | 159,600 | 8,091 | 0 |

The input solid-angle contributions were nonnegative. Using the local
Jacobian at one grid corner can extrapolate from a distorted cell. The
bounded operator solves for the actual local coordinates, rejects exterior
points and uses the same convex weights for all five components. It also
removes the amplitude and weights of a ray sample outside its beam clock.

An independent check propagated the eight corner contributions separately
through the same grid arithmetic. The bounded run had no negative corner
contributions. A further guard on the untapered part of the recorded RF
excluded 542 samples, all outside both depth windows. These are tests of
valid coverage. Field depths and lateral resolution still require
independent observations.

### Coverage after checking incident P times

The [containing-cell check](https://github.com/mspass-team/parallel_pwmig/commit/a26534bd94d956141d54e2c57775102f2c85785b)
can start from the previous verified cell along a ray when a grid lookup
misses the correct cell. All 24 regular-array volumes using the updated
P interpolation reproduced every stored sample, coordinate and mask
after this change.

For the irregular arrays, two independent RF comparisons used the
same 1,143 records, 1,141 contributing traces and 16,659 accepted beams.
Six additional ray tips at 821.78–821.99 km fell outside the incident
grid. The test checked every possible P cell for those tips and excluded
the affected beams. The earlier remapping comparison above used 16,665
beams.

| Window | Valid samples with bounded image remapping | Valid samples with verified P and image cells |
|---|---:|---:|
| Full grid | 390,155 | 390,142 |
| Within 85 km of d410 | 84,049 | 84,049 |
| Within 85 km of d660 | 89,874 | 89,874 |

The four- and seven-method comparisons used identical beam membership.
The table reports the seven-method run with a common untapered time
window. The four-method kernel-length comparison uses a narrower time
window shared by all four RF inputs. Neither run produced negative
solid angles. The [coverage table](gcl_coverage.csv) distinguishes
the original interpolation, bounded image remapping and the verified
P and image cells.

## Synthetic model and source

The 2,400 × 1,800 × 910 km Cartesian domain has Gaussian depth changes
of +14 and −16 km centered at (−200, +140) and (+210, −160) km. The
standard deviation is 300 km. A cosine-squared taper starts at
|E| = 750 km and |N| = 650 km and vanishes at the edges. Receiver
coordinates are offset by 3 km east and 7 km north on an 80 km lattice.
Densities from top to bottom are 3500, 3850 and 4300 kg/m³.

DGRtm uses 32 × 24 × 50 degree-three elements and three RK4 substeps
per 0.25 s step. SPECFEM3D Cartesian (`c67d3ae7`, FP64) uses
40 × 30 × 42 degree-four elements and 0.125 s steps. Its incident FK
velocity Ricker input peaks at 0.09 Hz and 110 s at bottom center.
The 0.5 s injection table uses a 0.125 s inverse transform step, so
divide velocities by four to restore input units. Use 0–310 s at
0.5 s spacing and a 1,242-point FFT. Stabilize by 1% of the peak
flat-model L power per trace in both models.

The [finite-duration migration operator](../ray_kernel.md) can additionally
apply travel-time corrections and signed response weighting inside the
ray loop. The three geometry comparisons above use single-sample imaging
throughout, keeping that operator fixed.
