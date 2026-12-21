# Frequency-resolved PWMIG attributes

Use [receiver-timed event migration](receiver_timing.md) for a single
shaped RF product. To compare several bands, shape copies of the same
RFs and use the same pseudostation and residual-slowness grids during
plane-wave stacking. Keep the processing choices that define the input
support and normalization fixed. Pass the resulting native beam
ensembles to `migrate_bands` in the same order for every band.

```python
from pwmigpy.pwmig.frequency import FrequencyStack, migrate_bands

def migrate(event):
    return migrate_bands(
        {"low": event.low_beams, "high": event.high_beams},
        event.parent_grid,
        event.incident_p_grid,
        event.incident_slowness,
        event.s_perturbation,
        event.vp,
        event.vs,
        event.control,
        event.output_grid,
        event_id=event.source_id,
        grid_id="fixed-coordinate-and-depth-grid",
    )

images = event_bag.map(migrate).fold(FrequencyStack.merge).compute().images()
```

Each band value is a sequence of `ThreeComponentEnsemble` objects, one
per residual component. Use relative clocks and retain the pseudostation
indices and beam metadata from plane-wave stacking. The native kernel
preserves [signed T/R/L output](receiver_timed_polarity.md) and remaps
onto the common output grid. The wrapper checks equal beam membership,
geometry, relative clocks and solid-angle coverage across bands.
The default component is radial. Use `solid_angle_cutoff` for a common
positive-coverage mask.

Equivalently, reduce signed numerators and solid-angle arrays saved by a
prior migration run.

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
