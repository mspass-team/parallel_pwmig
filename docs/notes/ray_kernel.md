# Signed finite-duration migration along Ps rays

[Compare the original rays and four successive migration stages on the same USArray beams](usarray_migration/README.md).

A beam can illuminate a trial conversion point over several time samples.
`RayKernel` specifies the **signed beam response to a unit scatterer** at
each ray depth, and an optional correction to its predicted differential
time. The native ray loop applies these quantities before remapping and
accumulation. The result is a three-dimensional vector image on the usual
GCL grid. No interface depths or search windows enter migration.

## Time and amplitude conventions

Let `τ` be the existing scattered-minus-incident arrival time referred to
direct P. For each depth, the new center is `τ + delay_s`. A positive
correction samples the beam later. For fixed paths, a first-order model
correction is the integrated scattered S slowness perturbation minus
the integrated P perturbation over the replaced leg. Use a consistent
reference model and clock. Do not add a correction already present in the
ray times. An additive correction does not bend either ray or move a
conversion point.

With signed response samples `K[j]` centered on zero, the native loop
linearly interpolates the three-component beam at
`τ + delay_s + j * dt`. It correlates in increasing lag order. For each ray
sample, define

```text
C = sum_j K[j] d(τ + delay_s + j dt)
E = sum_j K[j]²
```

The sample before rotation is `C/E`. The solid angle becomes `Ω E` after
the existing geometric smoothing. Consequently the first three channels
accumulate `Ω G R C`, where `G` is the GRT factor and `R` is the native
polarization transform. Channel 3 accumulates `Ω E` and channel 4 retains
the GRT diagnostic. In stack-only mode the geometric factors are one.
Add numerators and illumination separately across events and divide only
where total illumination is positive. This is response-energy weighting
on the interpolated time grid. It ignores cross terms between different
scatterers. Preserve the physical normalization of a response when
comparing events.

Compare equal event weights with the pooled integral on the same
co-registered fields. Disable clipping for a linear numerator.

```python
from pwmigpy.pwmig.gridstacker import gridstacker, gridstacker_control

control = gridstacker_control("gridstacker.pf")
control.clip_level = float("inf")
control.save_weight_data = True
gridstacker(docs, db, control, methods=["average", "illumination"],
            output_base_name="ps")
```

For each accepted event let `N` denote its signed three-component numerator
and `D` its channel 3 weight, or channel 5 for matched grids. The same
channel 3 cutoff applies to both methods. With finite clipping, replace
`N/D` by its clipped value before stacking. Clipping is skipped when the mean
of the three component median absolute deviations is zero.

| Saved field | Amplitude without clipping | Saved weight |
| --- | --- | --- |
| `ps_average` | mean of `N/D` | Number of contributing events |
| `ps_illumination` | `sum(N)/sum(D)` | Sum of local integration weights |

The corresponding `ps_sumwt_*` grids use -1 for unsupported cells.
Pooling gives stronger influence to directions with greater integrated
illumination. It does not correct uneven azimuthal sampling or estimate
noise covariance. Compare independent directions before interpreting relief.

Zero response energy, a missing sample at any nonzero tap, and depths
outside the knot interval give zero contribution to all five channels.
A measured zero amplitude still carries illumination. Both delay and
response are interpolated linearly in physical depth before evaluating
the energy. A constant kernel covers the full ray. The one-tap response
`[1]` at zero delay gives the ordinary sample.

## Use with MsPASS and Dask

Build the native extension and Python package from the same checkout.
A shared operator can be supplied directly to the event driver. This
example assumes beams at 0.05 s sampling shaped with a 0.125 Hz Ricker
pulse and an incident model compatible with receiver timing.

```python
from pwmigpy.pwmig.pwmig import migrate_event
from pwmigpy.pwmig.sensitivity import RayKernel

pulse = RayKernel.ricker(0.125, dt=0.05)
field = migrate_event(
    client, dbname, source_id, pf, "signed_image",
    receiver_timing=True, ray_kernel=pulse,
)
```

The analytic Ricker has unit peak and extends one period on each side.
It is a pulse-matching control. To use independently predicted travel
times, use `RayKernel([1.0], dt, depths_km, delay_s)` for a timing-only
control. To change both timing and weighting, pass a function that
returns a kernel for each live beam. The following example assumes
precomputed beam tables with one response row per physical depth.
Keep the same incident, residual and station geometry as the observed
beam when producing the tables.

```python
from pwmigpy.pwmig.sensitivity import ps_log_vs_sensitivity

def kernel_for_beam(beam):
    table = tables[beam["gridid"], beam["ix1"], beam["ix2"]]
    pulse = table["unit_sv_pulse"]  # one shared, odd-length response
    coefficient = ps_log_vs_sensitivity(
        table["p_s_km"], table["vp_km_s"], table["vs_km_s"]
    )
    return RayKernel(
        pulse, beam.dt, table["depth_km"], table["delta_ps_s"],
        gain=coefficient,
    )

field = migrate_event(
    client, dbname, source_id, pf, "elastic_image",
    receiver_timing=True, ray_kernel=kernel_for_beam,
)
```

Serial and Dask execution use the same code. Keep a callable serializable
and its captured tables small. The driver copies the input ensemble
before attaching an explicit kernel. For low-level `migrate_component`
or `migrate_bands`, use `kernel_for_beam(beam).attach(beam)` on each
beam in place. Use per-band coverage when energy or support varies by
band. A beam with saved `pwmig_ray_kernel` metadata still uses it when
the driver argument is omitted. Use an explicit unit kernel to override
it. Keep one physical sampling interval throughout each kernel table.

## Calibrated response and optional stationary noise precision

Construct a signed response from two RF predictions using the same
waveform processing, receiver projection, and lag clock. Apply equal
physical perturbations in opposite directions about a fixed model. Take
both odd-length windows about the model-predicted arrival on the beam
sample grid. A positive perturbation defines the positive model sign. For
example, the perturbation can be a displacement in metres or a
dimensionless change in log shear speed. The centered difference keeps
those units and the measured polarity.

```python
from pwmigpy.pwmig.sensitivity import RayKernel, RayNoiseWhitening

precision = RayNoiseWhitening.from_pre_p(
    independent_pre_p_rf, dt=beam.dt, half_width=160,
    reliable_band_hz=(0.064, 0.120),
)
kernel = RayKernel.from_injections(
    plus_rf, minus_rf, perturbation=0.02, dt=beam.dt,
    depths_km=depth_knots_km, delay_s=delta_ps_s, whitening=precision,
)
```

Here each predicted array has one row per depth knot, and the symmetric
perturbation is ±0.02 in log shear speed. Use a single row represented
as a one-dimensional array to share the response over all depths.
The example's band belongs to a specific measurement. For pre-P
samples, use independently acquired RF noise in the same amplitude
units, sampling interval, conditioning band, and beam convention as the
data. The estimator averages the demeaned windows' periodograms.
When supplied, `reliable_band_hz` constrains the fit to frequencies
carrying the measurement and bounds the extension outside that range.
Smoothing follows the measured record resolution and the finite FIR is
tapered. The example has an 8 s filter half-width at 0.05 s sampling.
Account for the time support when choosing it.

The finite symmetric filter `W` defines the precision metric
`C⁻¹ = WᵀW`. The native numerator correlates `WK` with `Wd`, and its
energy term is `||WK||²`. Migration does not whiten the beam a second
time. The driver filters a copy of the beam, erodes each recorded support
interval by the filter half-width, and applies the full convolved
response. All nonzero taps of that effective response still need valid
interpolation brackets. In raw-data terms the required span can grow by
twice the filter half-width on each side. No recorded values are supplied
across gaps or past the recording endpoints. For a unit white-noise
control use `RayNoiseWhitening([1.0], beam.dt)`. Omitting `whitening`
uses the original signed operator.

This model approximates local, stationary temporal noise on the beam.
It does not account for covariance across stations, across beams, or
between different scatterers. A full three-dimensional sensitivity kernel
requires three-dimensional propagation and an appropriate RF measurement. In the
independent synthetic check, an unconstrained inverse spectrum amplified
frequencies outside the reliable band and degraded relief recovery.
The restricted fit preserved the expected pulse spectrum. Location errors
were similar to those obtained without whitening.

For an independent change of path coordinates and slownesses, see
[traced rays](traced_rays.md). See the [matched field measurements](usarray_migration/README.md#measuring-the-rf-response-and-noise)
for the separate effects of the pulse and the precision estimate.

## Local elastic sensitivity

The helper gives the derivative of transmitted SV displacement with
respect to a unit increase in lower-side log shear velocity, at identical
isotropic reference material on the two sides. Density and P velocity
are held fixed. Use the local horizontal slowness magnitude `p` at each
depth. For a horizontal plane, positive horizontal displacement along
propagation and depth positive down, upgoing P and SV have directions
`Vp (p, −qP)` and `Vs (qS, p)`. With `q = sqrt(1/v² − p²)`, differentiating
continuity of displacement and traction gives

```text
∂t_PS / ∂log(Vs_lower) = 2 Vp Vs p (qP + p²/qS).
```

The coefficient vanishes at normal incidence. It requires propagating P
and SV. The caller supplies the remaining transmission, signed receiver
projection, acquisition and RF transfer in `unit_sv_pulse`. Use `gain` for a signed scalar per knot when the pulse
shape is shared. A different signed response per depth can be passed as a
complete two-dimensional array to `RayKernel` without `gain`.
Apply each factor only once. The operator acts along the native 3-D ray.
Off-ray scattering, multipathing and coupling between different subsurface
points require additional propagation information.

The [two-solver reference sections](rf_relief/README.md) document the
underlying geometry and the point-sampling control.

## Signed response on the same beams

The previous [geometry check](rf_relief/README.md) varies geometry
and support. Here the geometry is fixed. Each of two elastic solvers
supplies flat and undulating models with north and south incidence.
Three imaging operators applied to these eight inputs give 24 native
volumes. The point-sampling fields reproduce the earlier corrected
volumes sample for sample. None of the three operators receives a
target depth, a local interface displacement or the shape of the
undulations.

![East–west sections and paired depth profiles](rf_relief/kernel_ew.png)

![North–south sections and paired depth profiles](rf_relief/kernel_ns.png)

The solid red and dashed blue traces are the undulating and flat
models at the same grid point. Each column has one amplitude scale
across both cuts. The prescribed surface is shown only for evaluation.
The three columns use the following measurements.

1. Point sampling uses the receiver-timed differential lag.
2. The Ricker control uses a 0.125 Hz pulse scaled to the zero-lag
   amplitude of the predicted primary response at each depth.
3. The elastic primary response uses the actual measurement band
   0.064–0.120 Hz, the prescribed 0.09 Hz source power and the 1%
   RF stabilization level. Both finite-duration kernels include
   the local conversion coefficient, overlying primary transmission
   and receiver projection. Both extend 16 s on each side of zero
   on a 0.05 s beam clock. There is no extra time correction.

We added the two radial numerators and illumination fields separately.
The common aperture requires both directions in all configurations
over the complete ±100 km depth window. It includes 83 columns at each
horizon. The geometry experiment uses a different intersection because
it also includes the original ray paths. In all 24 volumes paired by
direction, interpolation to the prescribed surface gives a positive
radial amplitude at every common node.

| Undulating model | Positive largest-magnitude peak, point / Ricker / elastic | Depth RMSE of largest positive sample, km, point / Ricker / elastic |
|---|---:|---:|
| DGRtm d410 | 50 / 61 / 66 | 10.36 / 10.31 / 10.02 |
| SPECFEM3D d410 | 19 / 41 / 55 | 9.50 / 8.93 / 9.91 |
| DGRtm d660 | 83 / 83 / 83 | 4.65 / 6.14 / 6.83 |
| SPECFEM3D d660 | 83 / 83 / 83 | 7.25 / 8.25 / 8.07 |

Peak searches use native samples within 55 km of the nominal depth.
The elastic response reduces the number of d410 profiles dominated
by a negative side lobe. The positive peak often remains at a similar
depth, and the point sample locates the d660 peak more accurately in
this experiment. These results support keeping the response optional.
The [measurements](rf_relief/kernel_scores.csv) include both peak
criteria, the flat controls and the power ratio between ±25 km of the
known surface and the two 45–85 km flanks.
