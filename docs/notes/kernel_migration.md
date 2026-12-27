# Signed finite-frequency boundary imaging

See [the elastic benchmark](rf_relief/displacement.md) for signed displacement,
inter-horizon leakage and independent-direction predictions.

The optional `pwmigpy.pwmig.kernel_migration` module accepts RF residuals
and Jacobians from an external elastic solver. Subtract the reference RF
from the observation. Each Jacobian row is the derivative of the predicted
RF with a fixed preprocessing operator. Match each row's time or frequency
sample, station, event, component and clock before accumulating.
Columns share an ordered
physical basis across events. Positive-downward interface displacements
give updates with positive values for deeper interfaces.

## Solve correlated boundary updates

`solve_kernel_update(boundary, residual, noise_std, damping=..., volume=...)`
fits all boundary coefficients jointly using sparse LSQR. Stack measurement rows
from independent events in the same model basis before solving. Supply a positive
boundary damping in those basis units and scale the optional shared volume
columns to a unit prior. For example, a column computed
per meter returns a boundary update in meters. A volume column computed for
a one-standard-deviation perturbation returns an update in standard deviations.
The unit prior is applied once across all event rows.

The diagonal image is useful for signed sensitivity and illumination. Overlapping
kernel columns can make its step a poor prediction of the measured RF residual.
Use the joint update to account for those column correlations and test its
predictions on independent measurements. The result includes the weighted data
residual norm, penalized normal-residual norm, solver stop code and iteration
count. LSQR raises an error if it stops without converging.

Dask can generate the compact Jacobian row blocks in parallel. The joint solve
operates on those assembled sparse rows and avoids a dense grid normal matrix.
Use [full-field adjoint imaging](adjoint_migration.md) when the full
measurement Jacobian cannot be assembled.

For a fixed velocity model, set aside an entire direction before fitting.
The following example assumes each training block has a sparse Jacobian,
a residual array and a noise array of the same shape as that residual.
The Jacobian row order matches the flattened RF array.

```python
import numpy as np
from scipy.sparse import vstack
from pwmigpy.pwmig.kernel_migration import solve_kernel_update, spatial_prediction_score

fit = solve_kernel_update(
    vstack([b.boundary for b in training], format="csr"),
    np.concatenate([b.residual.ravel() for b in training]),
    np.concatenate([b.noise_std.ravel() for b in training]),
    damping=damping,
)
prediction = (held.boundary @ fit.boundary).reshape(held.residual.shape)
score = spatial_prediction_score(
    held.residual, prediction, held.cluster_ids, noise_std=held.noise_std
)
```

Use a separate validation split to choose damping. Keep the final test
direction out of both fitting and parameter selection.

## Map signed sensitivity and illumination

```python
from dask import delayed
from pwmigpy.pwmig.kernel_migration import kernel_terms

terms = [
    delayed(kernel_terms)(
        event.boundary, event.residual, event.noise_std,
        model_id=model_digest, volume=event.volume,
    )
    for event in measurement_blocks
]
while len(terms) > 1:
    pairs = [left.merge(right) for left, right in zip(terms[::2], terms[1::2])]
    terms = pairs + (terms[-1:] if len(terms) % 2 else [])
image = terms[0].image().compute()
```

Use a digest tied to the reference model, parameter ordering, physical
units and prior scales. Include only disjoint measurements. Provide
independent noise standard deviations or supply jointly prewhitened blocks with
unit noise scales. Convert each Jacobian column to the response for one
prior standard deviation of the corresponding parameter.

For whitened boundary and volume Jacobians H and V, and whitened residual
r, the reducer accumulates Hᵀr, diag(HᵀH), HᵀV, VᵀV and Vᵀr.
It adds the unit volume prior once after merging all events. The resulting
gradient is HᵀQr and the illumination is diag(HᵀQH), for
Q = I − V(I + VᵀV)⁻¹Vᵀ. The gradient preserves sign. Volume elimination
couples events through their common basis. Eliminating separately by event
would give different results.

The diagonal ratio of signed gradient to illumination is a diagnostic.
It is NaN where illumination vanishes. Use the joint solve above to infer
displacements while accounting for boundary column correlations. Keep the
reducer's volume basis compact because its volume normal matrix is dense.

## Check lateral predictions on held-out directions

`spatial_prediction_score(observed, predicted, blocks, noise_std=...)`
takes unwhitened RF changes from held-out stations and their predeclared
geographic cluster IDs. Use an independently held-out illumination direction.
Supply matching arrays with shape `(stations, samples)` or
`(stations, bands, samples)` and broadcastable positive standard deviations.
For example, use `sigma[:, None]` for station-specific noise on a 2-D array.

The score removes each lag and band's inverse-variance weighted station mean
from observations and predictions separately. This tests lateral contrast after
removing the RF change common to the direction. The returned `gain` is the
fraction of centered, weighted observed energy explained. A perfect prediction
gives one, a predictor with no spatial contrast gives zero, and a prediction
that increases centered error gives a negative value. Constant or numerically
constant observations return zero for both fields and provide no lateral
evidence.

The returned `spread` groups the gain residual by whole geographic cluster so
adjacent time samples do not count as independent observations. The cluster
spread is a repeatability heuristic. Interpret it alongside coverage and
independent directions, and retain the reference model where the observations
do not support lateral change.
