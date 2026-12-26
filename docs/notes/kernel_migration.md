# Signed finite-frequency boundary imaging

The optional `pwmigpy.pwmig.kernel_migration` module accepts RF residuals
and Jacobians from an external elastic solver. Jacobian rows correspond to
observed-minus-reference RF measurements with a fixed preprocessing
operator. Match each row's time or frequency sample, station, event,
component, and clock before accumulating. Columns share an ordered
physical basis across events. Positive-downward interface displacements
give updates with positive values for deeper interfaces.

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

The step is the signed gradient divided by illumination. It is a diagonal
approximation to the joint boundary update. A step can be large in weakly
illuminated cells and is NaN when illumination vanishes. Inspect the
illumination, compare independent directions and inspect sensitivity to
the volume prior before interpreting steps as displacements. Boundary
off-diagonal resolution and noise correlations remain outside the
diagonal step. A full solve would need the full Hessian or its action.
The volume normal matrix is dense and the volume basis should be compact.

Kernel imaging produces values in the supplied physical basis. It does
not produce a geometric migration volume or estimate a depth correction
for that volume. The existing geometric `migrate_event` and
`migrate_bands` entry points retain their behavior.
