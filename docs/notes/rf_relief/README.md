# Direct PWMIG images of d410 and d660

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
| Residual S rays + bounded remap | Same corrected rays and receiver clock | [Recorded beam times](https://github.com/mspass-team/parallel_pwmig/commit/a7aba1e62a98d1671570fee1f0a43d3d24c9f905) and [eight-corner cell interpolation](https://github.com/mspass-team/parallel_pwmig/commit/2943db203e62a6560b4a44c73ce2d680a3eb8f9a) |

The first comparison includes changes in polarization and geometric
weighting as well as ray paths and timing. The second isolates time
support and spatial remapping. The table counts positive radial amplitudes
at the prescribed interfaces. Each value comes from a linear interpolation
between native depth samples on the common aperture. The same mask
requires both incident directions throughout the displayed ±100 km
window for all configurations, including the flat control.

| Synthetic input | Original rays | Residual S rays | With bounded remap |
|---|---:|---:|---:|
| DGRtm d410 | 0/83 | 83/83 | 83/83 |
| SPECFEM3D d410 | 0/83 | 83/83 | 83/83 |
| DGRtm d660 | 10/80 | 80/80 | 80/80 |
| SPECFEM3D d660 | 10/80 | 80/80 | 80/80 |

**Polarity and focusing are separate checks.** The change in sign comes
from the first comparison. With the corrected geometry, both solvers
already give a positive response at each prescribed interface. For d660
the strongest absolute sample within ±55 km of 660 km is positive at
all 80 nodes. Its depth RMSE changes from 4.62 to 4.50 km on DGRtm and
from 7.04 to 6.81 km on SPECFEM3D with bounded remapping. These changes
are smaller than a single depth sample.

At d410, a side lobe often wins the same absolute-peak search. With the
bounded remap the search reaches an edge at 34 of 83 DGRtm nodes and
65 of 83 SPECFEM3D nodes. The true interface passes through a positive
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
   noise. The [source and model description](displacement.md) gives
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

## Irregular-array coverage on measured USArray data

A separate comparison held 1,143 measured station records fixed in 16
regional panels from 15 distinct earthquakes. A total of 1,141 records
contributed to 16,665 beams. These are 16 grids of 19 × 15 × 165 samples.
Counts include separate observations of the same geographic locations.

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

[Regional coverage and support masks](gcl_coverage.csv)

## Related experiments

The [relative displacement study](displacement.md) compares surface
estimates, an independent prediction test and a separate output-wavelet
experiment. It uses an earlier single-ray replay with a common spatial
mapping. The PSF fit, sparse signed displacement estimate and elastic
adjoint have no role in the three direct images above. The standard
event driver continues to produce a three-dimensional signed image.
