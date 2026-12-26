# Signed finite-frequency boundary imaging

The optional `pwmigpy.pwmig.kernel_migration` module accepts RF residuals
and Jacobians from an external elastic solver. Jacobian rows correspond to
observed-minus-reference RF measurements with a fixed preprocessing
operator. Match each row's time or frequency sample, station, event,
component, and clock before accumulating. Columns share an ordered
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
Use the full-field adjoint API when the Jacobian cannot be assembled.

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
