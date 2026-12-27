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

## Measuring the RF response and noise

This branch starts with the third column's differential times and
the fourth column's common 0.125 Hz pulse. It replaces that pulse
without applying the elastic angle factor. Eight records per event
were chosen by a hash of their identifiers. Keep the observed L.
Replace the two transverse-to-L channels in the inversion window with
pre-P noise from the same station. Inject ±0.02 times the tapered L
into SV at 25, 55 and 85 s and process each sign through the fixed
20 Hz group-sparse solver. Divide the difference by 0.04. Repeat the
middle measurement at half amplitude. The event median uses all eight
finite responses, including budget-limited solves. Of 1,144 records,
1,129 converged on every calibration trial.

The normalized pulse shape is shared within an event and the gain is
interpolated in lag. The median fraction of discarded response energy
is 0.29%. Unperturbed receiver functions of the pre-P background
estimate noise color. This proxy excludes the target SV coda but shares
samples with the solver's noise estimate. It omits station and beam
correlations. Restrict the precision fit to the central 99% of the ideal
output pulse power, approximately 0.039–0.256 Hz. This restriction acts
after deconvolution. The whitening filter extends 1 s each way. Both
the pulse and the beam receive the same filter. The final step scales
both numerator and illumination by inverse event noise variance.

All 257 panels retain the same reference support. Values below are
[median paired changes across eight regions](measurement-effects.csv).
The CSV uses `kernel`, `response`, `bounded` and `bounded_precision`
for the four successive operators.

| Added term | Depth | Contrast (dB) | Raw cosine | Lateral margin | Width (km) |
| --- | --- | ---: | ---: | ---: | ---: |
| Measured pulse | d410 | −0.057 | −0.007 | −0.002 | +0.103 |
| Measured pulse | d660 | +0.053 | −0.042 | −0.020 | +0.151 |
| Bounded whitening | d410 | +0.010 | −0.003 | −0.033 | −0.062 |
| Bounded whitening | d660 | +0.046 | +0.009 | +0.020 | −0.152 |
| Event noise level | d410 | −0.085 | −0.049 | −0.017 | −0.121 |
| Event noise level | d660 | +0.063 | −0.034 | −0.038 | −0.220 |

These small contrast changes do not establish better structural
recovery. In a separate DGRtm experiment, the north incidence supplied
a reference RF pulse. South and oblique incidence supplied the images.
The flat and undulating models share noise within each direction.
The noise used for precision estimation comes from independent events.
Across 83 common columns, the RMS errors of the rough-minus-flat
depth change for point sampling, calibrated projection and bounded
whitening were 6.40, 6.27 and 6.34 km at d410, and 1.95, 3.43 and
3.46 km at d660. That experiment uses the synthetic measurement band
of 0.064–0.120 Hz. Its pulse calibration is specific to its measurement.

See [measurement and whitening](../ray_kernel.md) and
[migration on traced rays](../traced_rays.md) for the separate controls.

## Separate propagation checks

[Signed Great Lakes sections](great-lakes-grt.png) and
[paired GRT measurements on the full aperture](ordinary-grt-effects.csv)
separate angular quadrature from the amplitude factor. The
[validation note](../traced_rays.md#which-part-of-propagation-changes-the-image)
includes the direct-P clock audit, synthetic polarization test, matched
three-dimensional paths and the full fixed-path control.
