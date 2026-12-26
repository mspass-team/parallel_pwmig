# Calibrating migrated reflector depth

The maximum of a migrated waveform can be shifted by the angular weights,
finite aperture, and nonzero residual slowness branches. Finite bandwidth
turns these depth-dependent effects into a location bias. Correcting the
absolute travel-time clock does not necessarily place the image maximum at
the reflector.

`pwmigpy.pwmig.psf.fit_depth_psf` estimates the depth and signed amplitude
of an isolated reflector with a set of synthetic migration responses. Use
a depth grid spanning the expected arrival range. For each candidate depth:

1. Forward model a unit perturbation at the candidate depth. Use a localized
   perturbation or a locally planar patch appropriate to the resolution
   being tested. For a radial model, an isolated converted phase can be
   simulated using the spherical P–S lag at each receiver and the receiver
   function's shaping wavelet.
2. Build plane-wave components using the observed receiver geometry, masks,
   time windows, receiver function filtering, aperture and residual slowness
   grid. Use the same receiver timing, velocity model, migration weights,
   event stack, and image grid as the observations.
3. Extract an identical image window from each signed response and the data.
   Give missing voxels zero weight in all images. Use a candidate-independent
   mask and, if available, relative inverse noise variances.

```python
import numpy as np
from pwmigpy.pwmig.psf import fit_depth_psf

# migrated_impulses is a sequence of signed image windows obtained by
# migrating unit perturbations at candidate_depths in the same order.
responses = np.stack(migrated_impulses)
supported = np.isfinite(migrated_window) & np.isfinite(responses).all(axis=0)
estimate = fit_depth_psf(migrated_window, responses, candidate_depths, supported)
print(estimate.depth, estimate.amplitude, estimate.correlation)
```

The function fits the amplitude of each response by weighted least squares
and selects the depth with the smallest residual. It preserves polarity and
returns the fit correlation. Each fit is independent and can run in a Dask
task after the event sums or on separately assembled compact windows. The
observed image is not modified.

The estimate is conditional on the template geometry and wavelet. Use a
window with one dominant reflector. Signals from overlapping reflectors can
shift the fit, especially when their spacing is below the width of the
migrated impulse response. A shallow and a deep response can become
indistinguishable with poor illumination. A low absolute correlation or a
peak on the search boundary should trigger review, and high correlation
cannot identify an incorrect velocity model or a wrong template family.
Validate with perturbations at off-grid locations and with plausible
wavelet and structure changes. This operation does not restore spatial
frequencies missing from the observations.
