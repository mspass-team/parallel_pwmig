# One receiver function through five migration stages

The receiver functions, stations and beam samples are fixed in this
comparison. Each column changes the migration operator. The experiment
uses 189,907 plane-wave beams in 257 regional event panels from 143
earthquakes. The local group-sparse RFs use the same 14,434 contributing USArray
records at 20 samples per second with no additional inversion bandpass.
All five stages use the default 0.125 Hz Ricker output. The corrected-ray
column exactly reproduces the archived default images in all 257 panels. The EARS
archive determines which records can be compared. No EARS waveform
enters these sections.

![Great Lakes east–west and north–south signed depth sections and crossing profiles](great-lakes.png)

Each row shows a signed radial slice of the native three-dimensional
image and the depth profile at the dashed line. The horizontal rule is
a nominal depth. There is no fitted surface, amplitude alignment,
per-trace peak shift or sign correction. Columns from left to right
are cumulative.

1. [Original migration](https://github.com/mspass-team/parallel_pwmig/tree/b4f2ca3b8d4e51276f629a35a062c6642d900f37)
   uses bottom-referenced incident times and the original S grid,
   geometric weighting and remapping. Replaying the same beams isolates
   migration from separate changes to the station stack.
2. [Corrected rays](../rf_relief/README.md) use receiver timing,
   the residual S branch and consistent polarization, travel-time
   interpolation and spatial support.
3. Add a fixed-path first-order S-minus-P correction from
   [US-SL-2014](https://doi.org/10.1002/2014GL061231), averaged over
   the stations in each beam using the same aperture weights.
4. Correlate with the [signed 0.125 Hz Ricker response](../ray_kernel.md)
   at that corrected time. Accumulate signal and sensitivity energy
   separately.
5. Retain the pulse and time correction. Multiply the kernel by the
   local primary Ps derivative for a perturbation of log shear speed,
   using spherical horizontal slowness and IASP91 velocities.

The three point samples use one color scale. Each projected amplitude
has its own response normalization. The scale for each column is fixed
across both cuts, the two depths and all eight regions. Red is positive.
Gray cells have no shared support. The side profiles use the same
display factors as the corresponding color panels.

[Northwest](northwest.png) · [Northern Rockies](northern-rockies.png) · [North Central](north-central.png) · [Great Lakes](great-lakes.png) · [Northeast](northeast.png) · [Southern Rockies](southern-rockies.png) · [South Central](south-central.png) · [Southeast](southeast.png)

## Coverage and independent-direction comparison

For display, intersect positive, recorded and non-extrapolated illumination
per event and voxel across all five stages. Sum signed numerators and
illumination within each incident sector and average illuminated sectors
equally. Choose the profile location from geographic distance and support
alone. The original grid removes substantial usable area from this
intersection. The shared mask retains 1,129,815 of the 3,022,856 event
voxels supported by the four updated operators.

For scoring, require at least three earthquake families and two sectors
from each opposing azimuth half throughout the complete ±85 km interval.
Require at least 12 such columns per region. Only five regions qualify at
d410 and three at d660. For d660 these are Great Lakes, North Central and
South Central. Missing regions have no score.

![Paired contrast and directional consistency across the five migration stages](paired-scores.png)

The target power covers ±25 km. The background is the mean power of the
two 45–85 km flanks. The raw cosine compares the two signed directional
stacks. The lateral cosine removes each depth's horizontal mean first.
Its margin subtracts the larger absolute lateral cosine of the two flanks.
On the overlap with the original rays, the median within-region contrast
change after the combined geometry and timing corrections is +4.54 dB
at d410 and +5.86 dB at d660. Raw cosine changes by +0.523 and +0.740.
The lateral margins change by −0.283 and +0.124. These changes include
several repairs and cannot be assigned to any single one.

The [five-stage measurements](five-stages.csv) and the
[four-stage measurements](four-stages.csv) use different masks.
Dropping the original operator from the intersection admits all eight
regions at both depths. The table gives medians of
[within-region changes](paired-effects.csv) on this broader mask.
Width is the full width at half maximum of an interior positive peak,
using only nodes with both crossings in each of the two images. The
minimum of 12 common columns also applies to the width comparison.

| Added term | Depth | Contrast (dB) | Raw cosine | Lateral margin | Width (km) |
| --- | --- | ---: | ---: | ---: | ---: |
| 3-D differential time | d410 | −0.213 | +0.001 | −0.015 | +0.146 |
| 3-D differential time | d660 | +0.009 | +0.014 | +0.079 | +0.550 |
| Signed projection | d410 | −0.449 | −0.016 | −0.007 | −0.102 |
| Signed projection | d660 | −1.152 | −0.076 | −0.021 | −1.945 |
| Elastic angle weight | d410 | −0.084 | −0.017 | +0.008 | +0.082 |
| Elastic angle weight | d660 | −0.325 | +0.004 | +0.009 | −0.057 |

All eight d660 comparisons show a narrower lobe after signed projection.
All eight also show lower power contrast and lower raw directional cosine.
The width alone therefore gives insufficient evidence for improved
spatial resolution. The corrected point sample remains the reference.
The [synthetic comparison](../ray_kernel.md#signed-response-on-the-same-beams)
uses known depths to test timing and polarity independently.
