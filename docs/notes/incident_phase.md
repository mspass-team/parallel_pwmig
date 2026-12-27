# Sample a traced incident P phase on S rays

## Fit the incident phase from direct P

Estimate one screen per event from calibrated longitudinal samples in
the P-relative frame, including at least 36 s before the catalog pick
and 13 s after it. The signed onset correlation excludes the target
station from its own template. Both the pick epoch and the predicted
arrival must be in the same absolute time standard. Elevation is
positive upwards and the reference arrival is at zero elevation.

```python
import numpy as np
from pwmigpy.pwmig.direct_p import (
    direct_p_residual, fit_phase_screen, measure_direct_p,
)
from pwmigpy.pwmig.phase_screen import (
    apply_direct_p_screen, surface_xy_km, trace_incident_phase,
)

arrival = measure_direct_p(longitudinal, t0_s, dt_s)
check = measure_direct_p(longitudinal, t0_s, dt_s, band_hz=(0.12, 0.8))
delay = direct_p_residual(
    pick_epoch, arrival.delay_s, reference_epoch,
    elevation_km=elevation_km, horizontal_slowness_s_km=p_horizontal,
    surface_vp_km_s=5.8,
)
keep = np.abs(arrival.delay_s - check.delay_s) <= 0.65
weight = np.where(keep, arrival.correlation ** 2, 0.0)
center = dict(center_lat_deg=center_lat, center_lon_deg=center_lon)
xy = surface_xy_km(station_lat_deg, station_lon_deg, **center)
screen = fit_phase_screen(
    xy, delay, weights=weight, scale_km=120.0, continuation="kriging",
)
boundary = apply_direct_p_screen(
    screen, label_lat_deg, label_lon_deg, **center,
    reference_phase_s=phase_s, reference_slowness_en_s_km=p_en,
    surface_speed_km_s=vp_at_label,
)
p_rays, p_values = trace_incident_phase(
    p_velocity_model, label_lat_deg, label_lon_deg, label_radius_km,
    boundary, p_depth_km,
)
```

Here `p_horizontal` is a magnitude in s/km. `p_en` is the upgoing
P slowness in local east and north coordinates at the surface labels.
The labels are flattened rows of a regular receiver lattice. Use the
same chart center for the observation and launch calls. Trace the
velocity model in the Cartesian frame of the Earth with the depth
normal appropriate to that model. Use the corrected receiver clock,
usually the interior subset of `boundary.phase_s` after removing the
P grid padding. Follow the sampling example below to pass the total
lag and its gradients to [native migration](traced_rays.md).

The strict default requires a query inside the observation hull with
two receivers within the correlation length. It fits a robust affine
trend and a Gaussian residual. The optional ordinary kriging fit uses
a constant mean and a Gaussian covariance. Its phase perturbation and
gradient decay smoothly away from the measurements. In either mode,
`screen.predict(xy).measured_support` identifies actual local coverage.
The uncertainty estimate is undefined outside this mask. The constant
`offset_s` restores the absolute datum for timing audits only.
Adding a constant to every observed P delay leaves the Ps lag unchanged.

Each task can measure the receivers, fit the screen and trace the P
lattice once, then reuse it for the residual S slowness components.
Keep the S beam labels, observed RF clocks and angular stencil fixed.
A residual already embedded in a reference boundary must be removed
from the observations before fitting another correction.

### Station holdout

![Direct P timing at withheld receivers](usarray_migration/direct-p-held.png)

Four spatial folds per layout exclude the held stations from the
waveform templates and the surface fit. Measurements must agree
between the 0.08–0.50 and 0.12–0.80 Hz bands to within 0.65 s and
use an IASP91 branch within 0.003 s/km of the archived slowness.
Each of the [48 layouts](usarray_migration/direct-p-held.csv)
contributes one RMS value, with 3,370 held station observations in
total. A station or event can recur in neighboring regions.

The median RMS was 0.361 s with the training-station median,
0.221 s with ordinary kriging and 0.409 s after permuting the
training residuals. Kriging reduced error in 46 layouts. On the
2,275 observations supported by both models, the strict fit and
kriging gave 0.178 s and 0.183 s. These holdouts guided the choice
of phase continuation. Assess deep conversion imaging separately
with independent incident directions.

## Interpolate at outgoing S rays

Use the same Cartesian frame and increasing depth coordinate for your
incident and receiver rays. The P lattice must be a rectangle of ray
labels, flattened in row-major order. Each depth layer interpolates
only inside triangles formed by labels within one lattice cell.

```python
import numpy as np

from pwmigpy.pwmig.incident_phase import IncidentPhase
from pwmigpy.pwmig.raytrace import pack_traced_geometry

# p_rays and p_values come from trace_incident_phase().
phase = IncidentPhase(
    p_rays, p_values, p_depth_km, p_lattice_shape,
    lateral_axes=np.stack((east_in_cartesian_frame, north_in_cartesian_frame)),
)
ps = phase.ps_phase(
    s_xyz, s_depth_km, s_travel_s, receiver_p_phase_s, s_supported=s_supported,
)
field = pack_traced_geometry(
    receiver_grid, s_xyz,
    np.where(ps.supported, ps.lag_s, 0.0),
    np.where(ps.supported[..., None], ps.incident_slowness_xyz_s_km, s_upgoing),
    s_upgoing, np.where(ps.supported, solid_angle, 0.0), ps.supported,
)
```

The receiver clock is the direct P arrival at each S receiver, on the
same phase datum used to trace the incident lattice. S travel time
starts at that receiver. Any required angular-quadrature support should
be included in `s_supported`. Keep finite structured geometry and
nonzero slowness placeholders at unsupported nodes as required by the
native packing API. The coordinates and slowness vectors in this
example are already expressed in `receiver_grid`'s Cartesian frame.

### Matched migration

![Signed radial depth sections and marked vertical profiles](usarray_migration/direct-p-sections.png)

The two holdout regions use the same group-sparse RFs at each stage.
The [marked columns](usarray_migration/direct-p-profiles.csv) retain
the signed response on the native grid, without shifting image peaks.
The three stages differ only in the incident boundary. The control
keeps the original P prediction. The measured and shuffled cases
use the same station positions and an identical 120 km covariance
scale. The test uses differential Ps gradient weighting and S
polarization transport throughout.

All 48 layouts retain their 41,688 original beams. The intersection
of all three fields has 664,568 supported samples across the layouts,
99.36% of the reference count. Each accepted column must cover the
complete 85 km half-window on both sides of the nominal interface,
with three source families and at least two sectors in each direction
split. Sectors contribute equally. The power contrast compares a
25 km half-window to the two 45–85 km flanks.

The [paired changes](usarray_migration/measured-phase-effects.csv)
below are medians of within-region differences across eight regions.
A negative change in peak-depth mismatch indicates better agreement
between independent direction stacks. Width uses only matched,
bracketed positive peaks.

| Measured phase against | Depth | Power contrast (dB) | Direction cosine | Peak-depth RMS change (km) | Width change (km) |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference | d410 | +0.012 | +0.007 | +0.308 | −0.035 |
| Reference | d660 | +0.078 | +0.022 | −1.048 | −0.184 |
| Shuffled | d410 | +0.029 | +0.018 | +0.454 | −0.026 |
| Shuffled | d660 | +0.059 | +0.025 | −1.889 | −0.266 |

The d660 effect is small. Correcting only one direction and holding
the opposite stack fixed reduces median disagreement power by 2.3%
in one direction and increases it by 0.1% in the other. The 5 km
sample interval and finite aperture limit any interpretation of the
width changes. Agreement between splits does not give the true depth.
