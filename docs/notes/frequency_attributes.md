# Frequency-resolved PWMIG attributes

Use `pwmigpy.pwmig.frequency.migrate_bands` to migrate one event's preshaped bands. Pass a mapping from band labels to ordered sequences of native residual-slowness beam ensembles. The native kernel handles signs, clock, incident P field, propagation, and remapping onto the requested output grid. The wrapper checks identical beam membership, geometry and relative clocks across bands, then requires the same solid-angle coverage after migration. The selected scalar component defaults to signed radial. Use `solid_angle_cutoff` to apply a shared positive-coverage mask.

Pass already migrated event numerators from an equivalent signed replay to the same reducer:

```python
from pwmigpy.pwmig.frequency import FrequencyStack

def attributes(event):
    return FrequencyStack.from_event(
        bands,
        event.signed_numerator,  # shape (band, *grid)
        event.solid_angle,      # shape (*grid), positive or zero
        event_id=event.source_id,
        grid_id="fixed-coordinate-and-depth-grid",
    )

stats = event_bag.map(attributes).fold(FrequencyStack.merge)
images = stats.compute().images()
```

Pass a stable grid ID that identifies identical coordinate and depth arrays. For a geographically restricted event, place its native cells at the matching common-grid coordinates and use zero coverage and numerator elsewhere. Pass one complete event image per record in the bag. The reducer rejects retries with overlapping event IDs, inconsistent band orders, incompatible grids or mixed quadrature modes.

For event (e), let (a_e=n_e/w_e) be its signed normalized image. The coherent signed image is (sum_e w_e a_e/sum_e w_e). Event-image power is its weighted second moment, (sum_e w_e |a_e|^2/sum_e w_e). Coherence is the ratio of coherent mean power to this event-image power. Equal and opposite events give zero signed image and zero coherence with positive power. Supply migrated Hilbert quadrature along with the in-phase numerator to evaluate complex agreement. For real input, coherence measures signed amplitude agreement. Each event image has already combined its stations and residual branches.

Coverage, valid event count and effective event count accompany the images. A single event gives coherence one for nonzero amplitude, so inspect the counts. Undefined cells are NaN. Compare bands under the same physical input support and control the shaping normalization before native migration.

## Train a band mixture

Use `fit_band_weights(training_sectors, "baseline", band_labels, mask=mask,
center_axis=0)` to fit nonnegative shares of full band images that already
include the common baseline. Supply one `FrequencyStack` per disjoint training
sector. The remaining share falls on the baseline. Pass `center_axis=0` for
node-by-depth arrays to remove separate spatial means at each depth, using only
nodes covered by both sides of each training fold. The boolean scoring mask
then selects the regression cells.

Training loss is the mean over sectors of the squared held-baseline prediction
error divided by its unadjusted baseline SSE. With `fit_gain=True`, a joint
nonnegative fit returns a global `gain` multiplying the normalized mixture.
Results also include the best baseline-only gain and its corresponding training
loss ratio. For validation, exclude the entire evaluation sectors from the
function call and apply the returned mixture to predictions in those sectors.
