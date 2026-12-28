# Paired Ps modeling and migration on a 3-D grid

Use this path when the individual receiver functions are available. The image
is a signed array indexed by two horizontal coordinates and depth. Every cell
can scatter. No boundary picks or calibrated depth shifts enter the calculation.

## What is being imaged

Let z increase downwards and use the Fourier transform with a negative
exponential. The incident P and outgoing S slownesses point along propagation.
The receiver clock is the measured direct P. With the same incident field used
for the conversion and its datum,

    τ(x, r) = TP(x) + TS(x → r) − TP(r)
    ∇τ = sP − sS
    τz = qS − qP

on the upgoing branch. In a layered model the horizontal S slowness u is
found from the actual source-point to receiver offset. The ray map is
Δx = Σ h u / qS, with h the traversed layer thicknesses and
qS = sqrt(Vs⁻² − |u|²). The incident horizontal slowness can differ by
receiver. A constant incident slowness represents a plane. This retains the
differential phase of [plane-wave migration](https://doi.org/10.1029/2001JB000216)
and avoids counting an arrival once per overlapping pseudostation.
The original [beam migration](aperture.md) remains available for archived stacks.

For weak variations at fixed density and Vp, δμ = 2μ δln Vs and δλ = −2δμ.
The first-order scattered displacement solves L₀δu = −δL uP. Contracting
the incident displacement and the shear Green tensor gives the signed factor

    R = (eS · sP)(sS · eP) + (eS · eP)(sS · sP),   eP = Vp sP.

Here eS is the fixed receiver component projected into the outgoing shear
plane and transported back to the scattering point. Keep its projection
magnitude. The homogeneous far-field volume term is
−ω² R exp(−iωτ) δln Vs / (2π distance). Integration by parts in z gives a
leading boundary term proportional to +iω. We use the cell-integrated vertical
derivative of ln Vs as the model coefficient and put horizontal cell area in
the gain. The predicted coefficient of the RF spectrum is

    Δarea × R × spreading × (iω) × pulse(ω) × exp(−iωτ) / (2π τz).

The layered spreading convention is 1 / (qS sqrt(det ∂Δx/∂u)). It reduces to
inverse distance for a uniform medium. At a flat stationary conversion point
the horizontal stationary-phase factor cancels the derivative phase and
recovers the positive transmission derivative in `ps_log_vs_sensitivity`.
The derivative sign and the radiation sign both matter. For the underlying
volume and surface constructions see [Bostock et al. (2001)](https://doi.org/10.1029/2001JB000330),
[Bostock (2002)](https://doi.org/10.1046/j.1365-246X.2002.01687.x) and
[3-D Kirchhoff GRT imaging](https://academic.oup.com/gji/article/192/3/1196/812588).

This is a leading-order, single-scattering, direct-branch approximation.
It drops derivatives of slowly varying amplitude in the integration by parts.
Near zero τz the boundary parameterization loses validity and the angular
gain tapers out. The layered helper omits multipathing, anisotropy, relative
transmission through the background interfaces and a second free-surface
correction. Use RFs already rotated into the matching signed convention.
For a laterally varying medium supply independently traced lags and gains
to `PsKirchhoff` directly. A fully elastic wave-equation calculation would
also have to propagate the source and adjoint fields and differentiate the
RF measurement, including the reference component. See
[de Jong et al. (2023)](https://academic.oup.com/gji/article/235/1/803/7220709).

## Compensating a finite aperture

For a locally horizontal conversion in the layered reference, the stationary
S branch has the receiver's incident horizontal slowness p. At each depth
the specular differential time is τ₀ = Σ h (qS(p) − qP(p)). Near that
stationary point, τ − τ₀ is quadratic in two lateral coordinates. After
rescaling them by the phase curvature, the area per unit excess time u
is constant to leading order. With angular frequency ω, the tapered
horizontal integral therefore contains

    ∫₀^∞ exp(−a u) exp(−iωu) du = 1 / (a + iω).

Apply the following pair in both modeling and migration.

    a = 2π × excess_lag_decay_hz
    gain ← gain × exp(−a max(τ − τ₀, 0))
    pulse ← (∂t + a) wavelet

The second term compensates the complex response of the tapered integral.
The existing slowness cutoff still controls angular sampling. Neither
the ray time nor the depth grid moves. The approximation assumes a
single stationary branch and slowly varying amplitude. A finite array,
dipping structure and scattering can violate these assumptions. The
default `None` retains the original derivative and gain.

In an analytic plane test using measured Great Lakes and Southeast
coordinates, the same receiver subsets and the same aperture were used
at 350, 500, 650 and 750 km. The reference was a unit elastic transmission
derivative with the independently integrated vertical slowness difference.
Across the eight cases, median complex transfer RMS over 0.05–0.22 Hz was
0.739 with the original aperture, 0.505 with the taper alone and 0.171
with the pair at 0.045 Hz. This tests plane-wave reproduction. Compare
[synthetic maps and signed sections](README.md) separately.

## Station records and Dask

The example uses a common Cartesian tile, horizontal distances in km, a
chronological, odd-length pulse centered at zero and live P-relative
SH/SV/L traces in a MsPASS `SeismogramEnsemble`. Supply one receiver ID and
one east/north coordinate pair per trace in the same order. Crop to the
common valid RF window before building the operator. Use the actual RF
resolution pulse or the shaping pulse appropriate to the input. A narrow
inverse band can yield a different response from the display pulse.

```python
from pwmigpy.pwmig.ps_scattering import layered_ps_response
from pwmigpy.pwmig.kirchhoff import PsKirchhoff, FresnelBasis, migrate_ps

def event_batch(ensemble, receiver_ids, station_xy, p_en, pulse, precision, *, decay_hz=None):
    if not ensemble.live or not len(ensemble.member):
        raise ValueError("Expected a nonempty live RF ensemble")
    lag, gain, response = layered_ps_response(
        station_xy, image_xy, depths, p_en, tops, vp, vs,
        wavelet=pulse, dt=ensemble.member[0].dt, excess_lag_decay_hz=decay_hz,
        cell_area_km2=dx * dy, component="SV",
        max_residual_s_km=0.45 / (max(dx, dy) * upper_frequency),
    )
    op, data = PsKirchhoff.from_ensemble(
        ensemble, lag, response, component=1, gain=gain,
        observation_ids=receiver_ids, id_key="sta",
    )
    return op, data, precision

basis = FresnelBasis(
    image_xy.shape[:2], (dx, dy), depths, local_vs, effective_frequency,
)
# Each event tuple supplies the six arguments to event_batch.
batches = [event_batch(*event) for event in events]
result = migrate_ps(batches, basis=basis)
image = result["projected"]
coverage = result["illumination"] > 0
```

For distributed execution, submit `event_batch` to the client in place of
the local calls and pass the resulting futures and `client=client` to
`migrate_ps`. Release input futures owned by the caller after use. A task
can also cover a disjoint station block. Limit a task's station count so
the two real geometry arrays of shape (station, east, north, depth) fit
on its worker. The operator stores only supported interpolation stencils.
Partitioning the image for inversion requires summing all tile predictions
at a receiver before forming its residual. Independent inversions of
overlapping tiles generally change the objective.

## One shaper and local illumination

For a signed direct image of RFs already shaped by a real, even pulse Q,
correlating with Q again gives a spectral factor |Q|². Passing an impulse
to `layered_ps_response` retains one copy of Q in the image. It preserves
the boundary derivative and optional aperture compensation. In a paired
comparison, center the impulse in the original window of zeros to keep
the same validity checks at both recording edges.

```python
import numpy as np
from pwmigpy.pwmig.kirchhoff import stack_ps_sectors

def one_sector(events, client):
    # Each tuple contains an ensemble, IDs, coordinates, p, pulse and precision.
    batches = []
    try:
        for ensemble, ids, xy, p, pulse, precision in events:
            impulse = np.zeros_like(pulse, dtype=float)
            impulse[..., impulse.shape[-1] // 2] = 1.0
            batches.append(client.submit(
                event_batch, ensemble, ids, xy, p, impulse, precision,
                decay_hz=0.045,
            ))
        return migrate_ps(batches, client=client)
    finally:
        for future in batches:
            future.release()

# Group complete source families before constructing independent direction folds.
result = stack_ps_sectors(
    (one_sector(events, client) for events in sectors), basis,
)
image = result["image"]
coverage = result["sector_count"]
```

For sector s, write Gₛ = B Fₛᵀ Wₛ dₛ and Dₛ = B diag(Fₛᵀ Wₛ Fₛ).
The stack is Σ(Gₛ / √Dₛ) / Σ√Dₛ. If Gₛ = Dₛ m locally, this returns m
for any positive sector illumination. The square-root factor gives less
influence to densely sampled azimuths than pooling all normal equations,
while avoiding equal votes from weakly illuminated sectors. Dₛ is a
smoothed exposure estimate. It omits the cross terms in the Hessian
of the projected model. The count measures contributing sectors after
smoothing. Intersect it with independent acquisition support before
scoring. Compute all weights, including the pre-P noise floor, within
each fold.

Use the full measured pulse for forward prediction, residuals and
least-squares migration when the observations include that response.
The single-shaper experiment changes the direct imaging condition.
Its impulse shortcut cannot reconstruct frequencies absent from the RF.

## Adjoint, illumination and the optional normal solve

F deposits each signed model coefficient on the two neighboring time samples
and linearly convolves with the response. Its transpose correlates and
gathers with exactly those coefficients. Both suppress any column whose
shifted pulse extends outside the trace. Incomplete recordings need an
explicit support decision. A zero in a recorded trace is a measurement.
W is a nonnegative precision per observation. The direct outputs are

* `gradient` is the sum of Fᵀ W d over all batches.
* `illumination` is the exact diagonal of the summed Fᵀ W F, including the
  cross term between the adjacent, fractionally delayed copies of the pulse.
* `score` divides the gradient by the square root of that diagonal.
  `normalized` divides by the diagonal. Both are zero at unsupported cells.
* `projected` is Bᵀ times the gradient when a symmetric basis B is supplied.
  The optional Gaussian basis uses reflecting lateral edges, preserves a
  constant layer and has default standard deviation 0.5 sqrt(z Vs / f).
  This is a paraxial approximation to lateral resolution. It does not
  impose any horizon depths. The original voxel illumination still refers
  to F. It is not the diagonal of Bᵀ Fᵀ W F B.

For a point-spread function apply `op.normal` to a single unit voxel.
A horizontal layer sums many such columns. A flat-layer profile cannot
establish a universal peak correction.

Positive `iterations` request a fixed-budget conjugate-gradient image
B x with normal equation (Bᵀ Fᵀ W F B + damping I)x = Bᵀ Fᵀ W d.
The damping is in absolute normal-operator units. Test it on independent
data and check the predicted station waveforms with `op.forward`. A small
training residual alone does not establish enhanced resolution. Small
singular values can amplify incoherent noise. The paired prediction and
residual updates borrow from [least-squares Kirchhoff migration](https://doi.org/10.1190/1.1444517)
and [plane-wave least-squares RTM](https://doi.org/10.1190/geo2012-0377.1).
The propagator here is a ray approximation to the elastic Green tensor.

## USArray direction check

The field comparison below uses the corrected production beam stack as
the reference. The original spherical master has a smaller usable
footprint. The [master comparison](README.md) keeps that geometry separate.

The frozen data contain 143 events, 257 regional layouts and 15,843
contributing receiver appearances in eight regions. Each image uses the
same station-local 20 Hz group-sparse RFs, with one 0.125 Hz output shaper.
For the station operator the admitted RF interval is −2 to 92 s and the
impulse retains the ±9 s wavelet support. The grid is 30 km horizontally
and 5 km in depth. The slowness taper ends at 0.45 / (30 × 0.22) s/km.
We used an Earth-flattened IASP91 background, a 0.125 Hz lateral basis
with Vs = 5 km/s and an excess-lag decay frequency of 0.045 Hz.
In each split use the reciprocal of the SV mean-square amplitude from
−30 to −5 s plus its station median as the precision. Normalize the precisions to
unit sum in each direction sector.

The direction folds keep event families together. At every depth in
the ±85 km interval both folds and the full image require three source
families and two sectors. The additional two-sector check at all
interpolation corners retains all 1,006 d410 and 1,125 d660 columns.
Contrast is 10 log₁₀ of the mean squared amplitude within ±25 km divided
by the average power in the two 45–85 km flanks. It includes side lobes
and real structure in the background. The direction cosine uses the
signed target samples. Peak measurements use the largest absolute
sample within ±55 km, with positive interior picks required in both
methods. Half-height widths require two crossings. Depth disagreement
is the RMS difference between direction folds on common positive picks.

![Regional power, width and repeatability changes](comparison/regional.png)

Against sector-balanced beams, median d660 contrast increased 1.21 dB
in the eight-region comparison, with gains in seven regions. The
positive lobe narrowed 3.68 km and the paired directional depth
disagreement fell 1.96 km. The cosine rose 0.023. The separate power
ratios against the shallow and deep backgrounds changed by +2.20 and
−0.73 dB. The d410 contrast rose 1.30 dB and the cosine changed by
−0.012. Northern Rockies d410 had only nine common positive depth pairs,
below the 12-pair reporting threshold.

The [regional measurements](comparison/regional-effects.csv) also give
the unbalanced native beam reference, the earlier station adjoint, the
compensated matched-pulse adjoint and a pooled projected score. Against
the native beam weights the d660 contrast change was +0.84 dB and the
cosine change was −0.069. Relative to the previous projected station
adjoint the corresponding changes were +2.30 dB and +0.143.
The different comparisons use the same geographic columns. Their
positive-pick subsets can differ. These exploratory tests do not
establish absolute field depths or an increase in lateral resolution.
All new choices are opt-in.

## First-order 3-D differential timing

Use `spherical_ps_delay` to evaluate a three-dimensional log-speed
perturbation on a layered spherical background. Let b be the specified
incident-wave datum, x the specular conversion point for one
receiver and depth, and r the receiver. The incoming phase perturbation
is set to zero at b. The P-relative correction in seconds is

    δτ = δTP(b → x) − δTP(b → r) + δTS(x → r)
    δT = −∫ δln(V) dt.

The two P integrals start at different positions on the datum. The P ray
through x has the same angular slowness as the direct P, with an angular
offset chosen so that it meets the back-propagated S ray at x. A lateral
anomaly entirely below x can therefore produce a nonzero δτ. For surface slowness p,
the reference horizontal slowness at radius ρ is p R / ρ. Midpoint
quadrature uses the interval velocities supplied by the caller. Include all
velocity breaks and output depths among the edges. Use physical depths
and the local surface slowness here, including when a flattened background
and chart-projected slowness were used to construct the original tile.

```python
from pwmigpy.pwmig.ps_timing import spherical_ps_delay

# delta_log_speed(phase, depth_km, latitude_deg, longitude_deg) returns a
# finite array of natural log perturbations at the supplied query points.
delay, valid = spherical_ps_delay(
    station_lat, station_lon, p_en_station_local, depth_edges_km,
    midpoint_vp, midpoint_vs, physical_depths, delta_log_speed,
    radius_km=6378.164,
)

# lag, gain and response came from layered_ps_response on this same tile.
# Use valid to exclude turns. Apply the delay exactly once, after the
# reference aperture has been computed.
op, data = PsKirchhoff.from_ensemble(
    ensemble, lag + delay[:, None, None, :], response, component=1,
    gain=gain * valid[:, None, None, :],
    observation_ids=receiver_ids, id_key="sta",
)
```

The timing arrays have one row per station and one column per target
depth. A turning branch returns zero delay and a false mask. The example
uses strict support. To reproduce the field experiment, retain the
reference gain on those samples and record the fallback count. A missing
tomographic value requires an explicit model-extension decision.
The local specular correction applies to the entire aperture for a
station and depth. It keeps the original radiation, slowness taper and
spreading. It does not bend off-axis rays in the perturbed medium.

### Independent velocity model

We used the [US-SL-2014 model](https://doi.org/10.1002/2014GL061231)
([model record](https://doi.org/10.17611/DP/9991778)) with a fixed 800 km
datum and intervals of at most 4 km. A 100 km cubic taper merges the
fractional perturbations into IASP91 at the edge of the finite grid.
Outside the grid the perturbation is zero. There were 97 receiver
appearances with a turning reference P ray among 15,843 used. These
retained their original 1-D phase. Halving the step changed delays
by at most 0.00033 s in three test panels. The independently tabulated
delays and the public function agreed within 1.3 × 10⁻¹² s across all
257 layouts, including the same validity masks.

At d660 the [paired timing check](comparison/timing-effects.csv) increased
median target-to-flank contrast by 0.57 dB and signed direction cosine by
0.048 when both clocks had to support the complete pulse. Against the
independent 1-D stack, contrast increased by 0.55 dB, depth-wise demeaned
cosine increased by 0.074 and paired peak-depth disagreement fell by
0.35 km. D410 showed no consistent improvement.

The table below compares the full single-shaper, compensated sector method
with 3-D timing against sector-balanced production beams. The 1-D timing
experiment above and this comparison use the same geographic columns.
All differences are medians of within-region changes. These comparisons
are exploratory. The velocity inversion used body-wave times independently of the RF analysis.
Some stations also supplied data to that inversion.
The same velocity model is used in both direction folds.

| Horizon | Contrast (dB) | Deep flank (dB) | Width (km) | Raw cosine | Demeaned cosine | Directional depth RMS (km) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d410 | +1.45 | +0.08 | −3.42 | −0.020 | −0.121 | −1.48 |
| d660 | +1.68 | −0.50 | −3.60 | +0.056 | +0.112 | −2.95 |

At d660 all eight regions gained contrast and seven reduced paired depth
disagreement. Against beams with native angular weighting the d660
contrast change was +1.32 dB, with a raw cosine change of −0.033.
The observed deep-flank deficit and the d410 direction results limit
the interpretation. No automatic change to existing workflows is made.

![Effects of the sector stack with 3-D timing across all eight USArray regions](comparison/regional-3d.png)

[Separate the regional plane response from the signed residual](plane-resolution.md) using the same receiver aperture and incident sectors.

## Directional phase weighting

Use the linear image for amplitude measurements. A second signed volume
highlights conversions that arrive in phase from different directions.
It uses the same rays, differential delays, signed radiation factors and
aperture. No picked interface, horizon depth or trace shift enters the stack.

Enable the quadrature channel on each sector reduction. The batches below
use the same MsPASS inputs and Dask futures as the [station example](#station-records-and-dask).

```python
from pwmigpy.pwmig.kirchhoff import migrate_ps, stack_ps_sectors

sectors = (
    migrate_ps(batches, client=client, quadrature=True)
    for batches in batches_by_direction
)
out = stack_ps_sectors(sectors, basis)
amplitude = out["image"]
detection = out["phase_weighted"]
coverage = out["effective_sectors"]
```

A Hilbert transform in **trace time** provides the second component.
Each RF is zero padded to twice its sample count, transformed and cropped
to its original clock. The same weighted adjoint migrates both components.
The extra channel adds one adjoint application and one real gradient tile
per batch. The Dask reduction combines gradients before extracting phase.

With the same projected illumination Dₛ and real gradient Gₛ as above,
let Hₛ be the projected quadrature gradient and wₛ = √Dₛ.
For N locally supported sectors the imaging condition is

    Zₛ = Gₛ + i Hₛ
    S  = Σ(Gₛ / wₛ) / √N
    C  = |Σ wₛ Zₛ / |Zₛ|| / Σ wₛ
    N_eff = (Σ wₛ)² / Σ wₛ²
    phase_weighted = C S

The real score S keeps the sign of the linear stack. Its √N denominator
uses the noise scaling of independent sectors with similar standardized
variance. Correlated coda and approximate illumination limit that model.
The [phase-weighted stack](https://academic.oup.com/gji/article/130/2/497/760640)
enters once, through the magnitude of the weighted mean phasor C. A zero
phasor contributes zero to the sum. With one supported sector and a nonzero phasor, C equals one
even for pure noise. Inspect `effective_sectors` and enforce independent
acquisition support. Neither S nor C is a calibrated probability.

### Paired field and elastic checks

The [regional changes](comparison/phase-effects.csv) compare C S to the
linear 3-D sector image on the same 1,006 and 1,125 columns described
above. Both direction folds compute their own phasors and normalization.
The entries are medians of eight within-region differences.

| Horizon | Contrast (dB) | Deep flank (dB) | Width (km) | Raw cosine | Demeaned cosine | Directional depth RMS (km) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d410 | +3.29 | +3.03 | −0.38 | +0.002 | +0.092 | +0.13 |
| d660 | +2.83 | +3.84 | −0.59 | −0.039 | +0.010 | +0.25 |

All eight regions gained contrast at both depths. Width changes are
smaller than the 5 km sampling interval. The linear image remains the
reference for depth, polarity and directional repeatability.

To isolate C, keep S fixed. Its median contrast gain from C alone was
2.66 and 2.08 dB at d410 and d660. Applying an independent uniform phase
rotation to each complete sector before forming C gave −0.52 and −0.34 dB.
Permuting the lateral columns of C while preserving depth gave +3.27 and
+2.72 dB. Each control uses 99 draws per region and the median of regional
medians. The last CSV column independently permutes the phasors in each
sector while keeping local illumination fixed. **The detector emphasizes a regional conversion. These controls
do not establish finer lateral resolution.**

In the [elastic controls](comparison/phase-elastic.csv), the mean d660
rough-minus-flat RMS error across both solvers and two independent noise
pairings decreased from 8.71 to 8.23 km. The amplitude ratio changed from
1.08 to 1.00 and spatial correlation from 0.52 to 0.54. At d410 the
correlation stayed low (0.13 to 0.12). The tests use the same specular
3-D delays and the same noise donors described below. These comparisons
are exploratory.

![Great Lakes and Southeast plans with coherence](comparison/phase-plan.png)

![Signed depth sections and vertical profiles](comparison/phase-section.png)

The plans and sections use the direction-matched masks. The two scores
share the 99.5th percentile of absolute S over the four displayed volumes.
The linear amplitude has its own scale. All products are evaluated on the
native chart before geographic interpolation. The earlier master comparison
uses its own event-by-event intersection.

## Controlled elastic wavefields with recorded noise

The two-direction test used 72 USArray receivers for each of Great Lakes
208672 and Southeast 197902. Their incident azimuths differ by 169°. Each
solver propagated the same 0.09 Hz source in five 3-D models. All scoring
uses the 32 d410 and 57 d660 columns supported by both beam apertures
through ±85 km. We measured the signed maximum within ±40 km of each
nominal depth and used three-point interpolation on the 5 km grid.
Prescribed relief enters only during scoring.

For the one-shaper sector stack, adding the smooth 3-D perturbation to
the layered model raised clean d660 depth RMSE from 2.55 to 5.47 km in
DGRtm and from 1.83 to 5.29 km in SPECFEM3D. Adding the compact path
scatterers changed the errors to 5.56 and 5.43 km. A separate transmission
test held the incident field at 40 km fixed. In that model, adding
crustal reverberations to first transmission changed the noisy d660
RMSE by less than 0.15 km in either solver. The full crustal change
also alters direct phase, transmission and free-surface rotation.

The table uses the complete crust, both path perturbations and the
undulating interfaces. Each entry averages two RMSEs from disjoint
recorded noise donors. The input SV and known-source controls use the
same beam path as the group-sparse beam result. All broad controls
use 0.045–0.220 Hz analysis on 0.5 s samples. The field input has a
different source spectrum and 20 Hz sampling.

| Input and migration | DGRtm d660 RMSE (km) | SPECFEM3D d660 RMSE (km) |
| --- | ---: | ---: |
| Filtered SV, matched beams | 8.18 | 8.04 |
| Known incident pulse inverse, matched beams | 9.43 | 9.27 |
| Station group sparse, matched beams | 8.41 | 8.82 |
| Same RFs, compensated 1-D sector stack | 6.63 | 6.69 |
| Same sector stack, specular 3-D correction | 6.23 | 4.39 |
| Same sector stack, 3-D correction for each admitted ray | 5.35 | 4.46 |

The narrow-band entries in the CSV use 0.064–0.120 Hz. They are a
source-band sensitivity check. The incident pulse limits their
transferability to the field.

The last two rows use the known smooth component of the synthetic
velocity perturbation with a common pulse-support mask. The specular
test supplies one shift per station and depth. The last row integrates
the S perturbation along each offset-dependent refracted path as a
diagnostic. The field experiment uses the specular approximation with
an independent model. The [stage measurements](comparison/elastic-stages.csv)
separate the timing controls and the measurement controls on this geometry.

Even with lower absolute depth error, the independent-noise rough-minus-flat
d660 correlation for the 1-D sector stack was only 0.48 and 0.61 in the two
solvers. Its d410 correlations were 0.12 and 0.13. The two noisy flat
images alone differed by 8.62 and 7.17 km RMS at d660. These controls
limit claims about resolved topography.

## Independent controls

On a 610.23 km horizontal weak boundary in a uniform medium with
Vp = 9.7 km/s and Vs = 5.1 km/s, the station-domain forward response was
compared with an analytic plane transmission. The signed pulse projection
was 0.9976–0.9991 of the analytic amplitude at horizontal slownesses
0.035, 0.055 and 0.075 s/km and Ricker peaks 0.075 and 0.125 Hz.
The comparison used 5 km horizontal quadrature, a tapered finite surface,
0.1 s samples and no temporal registration. Independent positive and negative
point impulses peaked at their input cell with unit signed normalized
amplitude in the matched discrete test. The latter tests the discrete
operator and its transpose. Absolute field depths also depend on the
incident clock, the velocity model and the RF phase.

## Distributed geometry and finite aperture

The two elastic simulators also supplied a common three-dimensional model
to several different USArray receiver layouts. Each layout was registered
in the same local synthetic chart. Four directions (287 records) illuminate
the undulating model and three (215 records) illuminate the dipping model.
Each comparison uses the same local group-sparse RFs in all columns.
The RF inversion band is 0.064–0.120 Hz. These examples isolate propagation
and imaging with no added noise.

![Signed depth profiles and sections through the undulating boundaries](paired-relief.png)

![Signed depth profiles and sections through the two dipping boundaries](paired-tilt.png)

The first two columns use the full nine-beam paths with solid-angle and
matched aperture weighting. The next two use station RFs. The signed source
response is the station's own longitudinal RF tapered over ±18 s around P.
The derivative is taken after tapering. The model grid spacing is 36 km
horizontally and 5 km vertically. A residual-slowness taper ends at
0.45 / (36 × 0.12) s/km. The lateral basis uses f = 0.092 Hz and Vs = 5 km/s.
The final column uses ten conjugate-gradient steps with damping set to
one percent of a spectral-radius estimate from six power iterations.
The black lines enter only the independent evaluation. Every section is
in its original depth coordinates.

The common central chart contains 141 eligible columns at d410 and
143 at d660. At least two reference layouts cover each entire ±85 km
window. The signed least-squares image has positive amplitude at every
prescribed boundary location. Its absolute undulating-interface peak errors
for d410 / d660 are 2.35 / 3.62 km for DGRtm and 2.60 / 3.06 km for
SPECFEM3D. For the dipping model, a signed whole-profile lag comparison with
the independent flat control recovered the two slopes within 6% for both
solvers. This comparison measures relative displacement. It does not correct
any voxel. The separate beam PSF treatment gave smaller absolute peak
errors in this experiment. The two tests measure different properties.

These noise-free controls establish sign, geometry and operator behavior.
They do not determine a production iteration count. Repeated least-squares
updates can fit inconsistent data, and smoothing changes the lateral
resolution. Check data prediction and reproducibility on independent
illuminations before interpreting structural detail.
