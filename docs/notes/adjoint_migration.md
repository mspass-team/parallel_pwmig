# Matrix-free three-dimensional RF imaging

See [the two-solver example](rf_relief/displacement.md) for a fixed three-step
depth solve, physical derivative checks and comparison with ray images.

A discrete DGRtm reverse sweep computes the gradient of an RF data
misfit with respect to each active interface vertex and each volume
parameter. `adjoint_terms` converts the loss gradient to the signed
imaging right-hand side in physical coordinates. Keep the boundary
and volume fields separate. Use the volume representation and common
grid in which you intend to solve.

```python
from dask import delayed
from pwmigpy.pwmig.adjoint_migration import (
    adjoint_terms, horizontal_grid_map, solve_adjoint_update,
)

blocks = [
    delayed(adjoint_terms)(
        event.depth_per_m,
        event.log_volume_gradient,
        model_id=model_digest,
        observation_id=event.observation_id,
        depth_mask=active_vertices,
        volume_mask=active_volume_components,
    )
    for event in events
]
while len(blocks) > 1:
    pairs = [left.merge(right) for left, right in zip(blocks[::2], blocks[1::2])]
    blocks = pairs + (blocks[-1:] if len(blocks) % 2 else [])
terms = blocks[0].compute()

update = solve_adjoint_update(
    terms,
    data_normal,
    depth_scale=4000.0,
    volume_scale=[0.006, 0.012, 0.020],
    prior_precision=1.0,
    maxiter=40,
)
```

The DGRtm loss uses predicted minus observed RF and includes the
observation metric in the receiver dual. The reducer takes the
negative gradient so positive interface image values correspond to
a direction toward increasing positive-down depth. Array storage
follows the supplied DGRtm basis. A model digest should identify the
reference geometry, coordinates, axis order, physical units and
parameter maps. If different events have rotated or distinct
grids, use the exact transpose of the model interpolation in
the adjoint and apply the forward interpolation in the tangent.
Matching dimensions alone are insufficient.

In the example, the model scales mean one dimensionless unit represents
4,000 m interface relief or the listed change in log density, log Vp and
log Vs. Let S be the active diagonal scale matrix and W the inverse noise
covariance. For each event, a caller-supplied `data_normal` evaluates a
Jacobian-vector product using the elastic tangent and linearized RF
measurement, applies W, and propagates the transpose to the model grid.
It returns the sum over events. This can also use Dask tasks on independent
events with fixed linearization. Sum the event data terms before applying the
shared prior. In scaled coordinates, CG solves with the operator
S Jᵀ W J S + αI. An optional reference offset adds the prior
gradient for the current model. The callback signature accepts and returns
`RFModelField(depth, volume)`. Use a fixed linear forward and adjoint pair
and verify their dot product before applying CG.

A single reverse sweep per event produces the right-hand side. Every normal
operator callback requires both a tangent and a reverse solve per event. The
module does not schedule those propagations. The accumulated signed field
alone has no illumination denominator or formal uncertainty. The joint solve
accounts for boundary and volume tradeoffs through the supplied full
operator, with no need to materialize a measurement Jacobian. An analysis of
illumination or model resolution needs additional normal operator probes.

## Connect the receiver and elastic operators

The following illustrates one event's contribution to the normal operator.
Supply the linearized elastic solve and its discrete transpose as callbacks.
Keep the native receiver clock, station order and up/east/north axes
identical. For a gather of calibrated velocities, MsPASS
`DGRtmRFMeasurement` differentiates both waveforms in the ratio and
applies the transpose of the supplied component rotation.

```python
def event_normal(delta):
    delta_velocity = elastic_tangent(push_model(delta))
    delta_rf = measurement.tangent(delta_velocity)
    source = measurement.adjoint(precision * delta_rf)
    return pull_model(elastic_transpose(source))
```

Here `push_model` maps a geographic increment to the event grid and
`pull_model` is its transpose. `elastic_transpose` returns derivatives
with respect to positive-down depth in meters and log material properties.
For a nonlinear outer step, refresh the elastic linearization and call
`measurement.relinearize(new_velocity)` to preserve the original measurement
water level. Hold both linearizations fixed during the inner solve.

The normal operator uses the positive transpose. For the right-hand side,
the misfit convention in `measurement.objective` already includes the
noise precision. Apply `adjoint_terms` to its back-propagated gradient
exactly once. Use the independent-direction [spatial prediction
score](kernel_migration.md#check-lateral-predictions-on-held-out-directions)
to test whether the update reproduces lateral structure.

### Add relative direct-P time when it is observable

A common time shift can cancel in a spectral ratio. The optional
[MsPASS relative P-delay operator](https://github.com/mspass-team/mspass/blob/7d67fe1b2991fb248bc5de81206f07fe44702dd6/python/mspasspy/algorithms/rf_dgrtm.py)
projects the direct L pulse onto a fixed time derivative and removes the
event-wide mean. Positive delay means a later arrival. In the SV/L case,
use the denominator row of the same native rotation. Supply a nonnegative
time-by-station window around direct P.

```python
from mspasspy.algorithms.rf_dgrtm import DGRtmRelativePDelay

arrival = DGRtmRelativePDelay(
    reference, dt, window, polarization=measurement.rotation[:, 1, :]
)

def receiver_normal(delta_velocity):
    rf = measurement.tangent(delta_velocity)
    delay = arrival.tangent(delta_velocity)
    return (measurement.adjoint(precision * rf)
            + arrival.adjoint(delay_precision * delay))
```

In the event calculation above, use `source = receiver_normal(delta_velocity)`
before calling the elastic transpose. For the data-loss gradient, replace
the two tangents with the respective predicted-minus-observed residuals.
Keep the original arrival template fixed across RF relinearizations. Use
the full event for centering, or reduce the station mean across partitions
in both forward and transpose operations.

This example uses a separable quadratic objective for small shifts. The
two measurements share a waveform. When a joint error model is available,
apply its precision once to the stacked residual before splitting the
receiver duals. Remove one dependent delay coordinate per event when
counting independent time contrasts.

## Use one geographic grid for rotated event models

`horizontal_grid_map` builds a sparse bilinear map from one geographic
`[north, east]` grid to an event's sample locations. Express the common axes
and all sample locations in the same length units. For an event centered
at `origin_en`, whose rotation maps geographic coordinates to local
coordinates, use `sample_en = local_mesh_en @ rotation + origin_en`.
Rows outside the geographic grid are zero. An optional event-grid taper
sets a fixed collar and applies symmetrically during forward and adjoint
operations.

Use separate maps for boundary vertices and volume sample positions.
The following example assumes identical vertical levels across events,
and geographic and event grid arrays ordered north then east.

```python
H = horizontal_grid_map(east, north, event_vertices_en, taper=vertex_taper)
V = horizontal_grid_map(volume_east, volume_north, event_samples_en)

# Depth [interface, north, east]. Return event gradients with H.T.
event_depth = (H @ geo_depth.reshape(n_interface, -1).T).T
event_depth = event_depth.reshape(n_interface, *event_vertices_en.shape[:-1])
geo_depth_grad = (H.T @ event_depth_grad.reshape(n_interface, -1).T).T
geo_depth_grad = geo_depth_grad.reshape(geo_depth.shape)

# Volume [north, east, up, property]. Return event gradients with V.T.
event_volume = (V @ geo_volume.reshape(V.shape[1], -1)).reshape(
    *event_samples_en.shape[:-1], n_up, 3
)
geo_volume_grad = (V.T @ event_volume_grad.reshape(V.shape[0], -1)).reshape(
    geo_volume.shape
)
```

Pass the returned geographic gradients to `adjoint_terms` before merging.
For a shared matrix-free solve, apply each event map before that event's
forward action, apply its transpose to the event gradient, and sum the
contributions. For a fixed reference, each event map can be cached in a
Dask worker and reused across iterations. The transpose sums contributions
without normalizing by coverage. The model scale, masks, and prior still
apply in common coordinates.
