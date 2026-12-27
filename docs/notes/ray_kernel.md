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
