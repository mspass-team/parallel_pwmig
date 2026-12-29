# Removing the finite-aperture response of a regional plane

A horizontal layer can migrate into a laterally varying image. The station
footprint, slowness aperture, signed radiation and RF bandwidth all enter
that response. This optional diagnostic separates the part predicted by a
regional horizontal model from the remaining signed wavefield. The default
migration and RF processing stay unchanged.

## Resolution operator

In the [first Born description of teleseismic scattering](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2001JB000330),
the perturbation of the elastic wave operator acting on the incident P
wave drives a secondary wavefield. Propagation by the background Green
tensor and projection onto the receiver component give a linear data
operator F. Here F is the [signed, ray-based Ps approximation](kirchhoff.md)
with the modeled RF pulse. The two independent elastic solvers supply
external checks on the approximation.

Let P replicate a signed depth vector across each horizontal slice.
A = F P is the data response of the entire horizontal subspace. It has
one column per sampled depth. No target horizon, topography, polarity
or peak adjustment enters the calculation. For station precision W,

    H = Aᵀ W A                 b = Aᵀ W d
    c = H† b                   d_plane = A c
    Q = A H† Aᵀ W              d_scattered = (I − Q) d

The pseudoinverse retains singular values of √W A above `rcond` times
the largest, with a numerical floor. The default 0.01 kept 36 of 102
depth modes in the elastic experiment. This truncation limits noise
amplification. It also leaves some plane energy in the residual.
The normal matrix retains interference between all depths and between
all lateral cells contributing to a plane. The implementation forms
one trace-by-depth design at a time. Only a depth Gram matrix, right-hand
side and grid shape enter the Dask tree reduction.

For a fixed linear imaging operator M the finite-aperture resolution
operator is M F. The two contributions are M Q F and M (I − Q) F.
The single-shaper migration uses a different temporal pulse in M and F.
Only a matched weighted adjoint gives the normal operator Fᵀ W F.
The separation must precede nonlinear phase weighting. A scattered
residual can also contain path effects, noise and errors in the background
model. Broad relief that projects into the plane subspace can be lost.

## Use with MsPASS receiver batches

Start with the [station workflow](kirchhoff.md#station-records-and-dask).
Group by incident sector. Each batch contains a modeling operator built
with the measured shaping pulse, the real signed RF matrix and station
precisions. Use the same clock, grid, precision normalization and support
for each paired migration. For the single-shaper path, `direct_pulse`
is the compensated boundary response of a centered impulse with the
same padded duration as the modeling wavelet.

```python
import numpy as np
from pwmigpy.pwmig.kirchhoff import (
    fit_ps_plane, migrate_ps, separate_ps_plane, stack_ps_sectors,
)

def image_tile(groups, basis, direct_pulse):
    groups = [list(group) for group in groups]
    fit = fit_ps_plane(batch for group in groups for batch in group)
    profile = fit["profile"]

    def stack(predicted):
        def batches(group):
            for model, data, precision in group:
                if predicted:
                    data = model.forward(np.broadcast_to(profile, model.grid_shape))
                yield model.with_wavelet(direct_pulse), data, precision

        return stack_ps_sectors(
            (migrate_ps(batches(group)) for group in groups), basis
        )

    observed = stack(False)
    plane = stack(True)
    return observed, plane, separate_ps_plane(observed, plane)
```

For distributed execution, `fit_ps_plane(batches, client=client)` accepts
batch futures. Submit the prediction and equal-support pulse replacement
on workers with the fitted profile, then pass each sector's resulting
futures to `migrate_ps(..., client=client)`. Keep the original futures
until both passes finish. Each independent direction fold needs a separate
fit, including its own pre-P variance floor.

`separate_ps_plane` operates on two linear sector stacks before geographic
interpolation. It checks equal weights and counts. The caller must also
match the rays, basis and sector assignments. At each depth the common
reference is the mean of the predicted plane image weighted by the square
of the local stack denominator. This is the least-squares constant in
the numerator metric. The returned `scattered` volume is the observed
image minus the predicted plane image. Adding back the depth-only
`regional` reference gives `balanced`, with zero output off support.
The linear volume remains available for direct amplitude comparisons.

## Elastic controls

The [operator probes](comparison/resolution-probes.csv) use equal station
weights on two 72-receiver layouts. At 410 and 660 km, unit horizontal
sheets left 0.0021% and 0.0015% of modeled data energy after projection.
Four single-cell sources at interior and outer chart locations retained
97.2–99.2% of their energy. Their fixed-depth maxima stayed at the source
samples. These same-operator checks test algebra and aperture leakage.
They cannot establish resolution on independent wavefields.

The [elastic measurements](comparison/resolution-elastic.csv) use the
archived DGRtm and SPECFEM3D three-component records, the same broad
group-sparse RFs, crust and path perturbations, specular 3-D delays and
common masks as the [elastic benchmark](kirchhoff.md#controlled-elastic-wavefields-with-recorded-noise).
The known surfaces enter scoring only. The footprint covers 32 and 57
columns at 90 km spacing. It samples mainly one side of each anomaly.
For the synthetic comparison both stacks use the same central chart.

For each column take the largest signed sample within ±40 km of nominal
depth and interpolate an interior peak parabolically. Center each depth
map on its own mean. Lateral RMSE measures the difference from centered
truth. Gain is the regression slope against centered truth. The extrema
error averages horizontal offsets of the shallowest and deepest sampled
points. A broad extremum can change grid index under a small perturbation.
Entries compare linear → balanced images, averaging per-solver statistics
and, for recorded noise, two disjoint draws.

| Input | Lateral RMSE (km) | Gain | Extrema error (km) | Flat false relief RMS (km) |
| --- | ---: | ---: | ---: | ---: |
| d410 clean | 1.45 → 1.37 | 0.95 → 0.98 | 191 → 23 | 1.94 → 1.55 |
| d660 clean | 2.06 → 1.58 | 1.16 → 1.23 | 260 → 45 | 2.29 → 1.27 |
| d410 recorded noise | 7.99 → 7.98 | 1.86 → 1.82 | 166 → 101 | 7.43 → 7.45 |
| d660 recorded noise | 5.25 → 4.90 | 1.33 → 1.35 | 271 → 170 | 5.86 → 5.62 |

![Known and recovered lateral relief on identical chart samples](comparison/resolution-plan.png)

The d660 noisy direct depth RMSE decreased from 5.31 to 5.00 km.
Subtracting a separately migrated flat scene with the opposite noise
draw instead gave 8.71 → 9.17 km RMSE. The d410 difference remained
near 20.67 km. The gain remains excessive. Changing the cutoff to
0.005 or 0.02 left the noisy d660 lateral RMSE between 4.89 and
4.90 km. The flat image never calibrates the rough result.

## Independent USArray directions

The [regional measurements](comparison/resolution-field.csv) use the
[same 143 events and 257 layouts](kirchhoff.md#usarray-direction-check).
For each fold the prediction uses only that fold's observations and
illumination. True field relief is unknown. Compare the centered depth
maps across folds using their correlation, the RMS difference and the
ratio of smaller to larger RMS amplitude.

At d660, seven of eight regions reduced depth disagreement. The median
paired change was −0.99 km. The corresponding correlation and amplitude
ratio changes were −0.023 and −0.008. On d410 the median depth disagreement
increased by 0.34 km. Requiring interior positive peaks in both images
and folds and retaining the better illuminated half of the original
columns reduced the median d660 improvement to approximately zero.
Illumination here is the smaller of the two minimum stack weights
inside the search window.

The plane prediction alone had median d660 peak-map correlation 0.58
across directions, compared with 0.18 for the original measured image.
Shared acquisition and propagation geometry can produce repeatable
apparent relief. Use this control before interpreting either peaks or
the residual as topography. The evidence supports an optional aperture
diagnostic. It does not establish a general improvement in relief amplitude.

![Observed, predicted, scattered and balanced signed images on one scale](comparison/resolution-sections.png)
