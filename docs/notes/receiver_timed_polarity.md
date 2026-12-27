# Polarization and residual slowness in P-to-S migration

A plane-wave component from `pwstack_ensemble` stores its east/north slowness
relative to the P arrival in `dux` and `duy` (seconds per kilometre).
`migrate_component` takes an incident P slowness matrix and constructs the
outgoing S matrix by adding the common residual of the live component traces.
Inputs without either residual key are treated as zero-residual components.
A mismatched, incomplete, or nonfinite residual pair fails before ray tracing.
The incident P grid and the legacy base-phase correction still use incident P
slowness. `migrate_one_seismogram` takes the already constructed S grid.

## Signed native output

Let `P` and `L` be the upgoing P and S unit propagation vectors at the sample.
The native output is ordered `(T, R, L)`. For nonparallel rays
`T = unit(P × L)` and `R = L × T`. The R axis is the normalized projection
of P onto the plane normal to L. The surface rotation follows the upgoing S
ray azimuth. For a vertical outgoing ray it uses the incident azimuth. For
parallel local ray vectors the transport-frame transverse is retained because
no unique scattering plane exists.

The old native specular transform built its intermediate radial axis using a
downward S tangent but applied it to a surface-rotated radial velocity with
upward S orientation. It also rotated surface data using the incident P
azimuth. For horizontal layered models the old R output had the opposite sign
under the convention above. With nonzero residual slowness the old transform
mixed the transverse and radial amplitudes, and using the incident ray for
the S branch placed the image peak at a different location. Recompute
historical migrated volumes from their original beams and remove any
display-only sign compensation for the old polarity. A blanket sign change
on a stored image cannot recover an incorrectly backprojected component.

When combining vector fields, fast node-wise addition is reserved for
identical node coordinates. Distinct residual S grids are interpolated at the
physical locations of the destination grid, even when their dimensions and
reference frames match.

## Verification

The tests in `test_incident_slowness.py` use signed input displacements
and independently constructed dipping planes and phase delays to check the
native migration direction and depth. Transverse-polarized and vertical S
cases check the surface transport and singular limit. The tests estimate
depth at each S ray/plane intersection. A tilted interface's centre depth
is different from the depth sampled by a nonvertical S ray.

These checks address path geometry and signed polarization. The legacy
absolute GRT amplitude weighting is separate.

## Beam support and recorded lags

`pwstack_ensemble` rounds residual moveout to the nearest input sample.
It adds a station's aperture weight to the denominator only where that
station contributes a shifted sample. For a short trace, the other stations
can still supply the beginning or end of the beam. A measured zero
contributes its weight. Missing samples contribute neither data nor weight.

The beam retains the requested time axis. For a partially supported beam,
`pwstack_support` stores one or more pairs of inclusive start and end times
in seconds, separated by whitespace. For example, `0 12 15 80` on a
one-second grid leaves a gap at 13 and 14 s. Preserve this field when
saving beams. The standard migration routine checks both endpoints used
in time interpolation and zeros the amplitude, solid angle and GRT weight
at unsupported lags. A beam with no contributing samples is dead. For
older beams without this field, the recorded clock determines support.

When comparing GID receiver functions, check the complete-kernel lag
ranges in `RFdecon_properties` before stacking. The output wavelet can
extend beyond the range in which spikes were eligible. Restrict the
comparison to common lags and allow for residual moveout.

## Event image accumulation

Serial and distributed migration fold each residual beam onto the configured
image grid. Distinct ray grids can have the same shape and coordinate frame
with different node positions. Node-by-node addition is valid only when their
locations also match. The parallel event driver respects the same configured
`sliding_window_size` for in-memory and scratch-backed processing.

Scratch components from different invocations use separate files. The
event index retains its usual name and records the byte offsets needed to read
each component. Replaying a saved index adds its selected records on the
configured image geometry.
