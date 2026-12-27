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
