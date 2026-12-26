# Matrix-free three-dimensional RF imaging

A discrete DGRtm reverse sweep computes the gradient of an RF data
misfit with respect to each active interface vertex and each volume
parameter. `adjoint_terms` converts the loss gradient to the signed
imaging right-hand side in physical coordinates. Keep the boundary
and volume fields separate. Use the volume representation and common
grid in which you intend to solve.

```python
from dask import delayed
from pwmigpy.pwmig.adjoint_migration import adjoint_terms, solve_adjoint_update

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
