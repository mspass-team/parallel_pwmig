# Receiver-function imaging of known transition-zone relief

Two independent 3-D elastic solvers generated three-component synthetic
waveforms for the same deeper d410 and shallower d660. We estimated the
depth changes from two directions and used the other solver to predict
the RF at unseen azimuths. Only the receiver layouts and slownesses of the
two western tests came from USArray events.

**What the comparison establishes.** With known velocities and matched
flat controls, the three-step elastic adjoint gives 0.66–0.95 km RMS
error across the four surface maps. The compact signed kernel recovers
the sign of both deeper and shallower changes in independent single-layer
controls. The earlier ray and PSF methods remain competitive. The best
result depends on the horizon and the solver that generated the data.
These numbers describe **relative relief** in a no-added-noise experiment.

![True and reconstructed relief on a shared depth-change scale](relief.png)

## Recovered relief

Errors are unweighted RMS differences in km over the same 83 map locations.
Positive depth changes are downward. Gain on the maps is the slope
through the origin of recovered versus true relief. None of the methods
uses a fitted amplitude scale from the answer. Crosses mark the known
centers, overlaid only after fitting. Open circles mark unique maxima
in absolute relief.
The 80 km map spacing limits location precision. Where the largest value
is tied, the metrics give the full range of distances to the true center
and leave the single-location estimate empty. The full-field maxima lie
45 km and 50 km from the known d410 and d660 centers in both data sets.

| Readout | DGRtm d410 | DGRtm d660 | SPECFEM3D d410 | SPECFEM3D d660 |
|---|---:|---:|---:|---:|
| Upstream ray | 3.01 | 9.14 | 3.20 | 9.12 |
| PR ray | 1.07 | 0.97 | 3.12 | 1.19 |
| PR ray + PSF | 1.14 | 0.55 | 1.60 | 0.71 |
| Signed kernel | 1.58 | 1.88 | 0.70 | 1.55 |
| 3-D adjoint | 0.75 | 0.86 | 0.95 | 0.66 |

The upstream d410 registration on DGRtm uses a flat peak at the edge
of the ±35 km search at all 83 cells. With a wider ±55 or ±70 km search,
all peaks are interior. Upstream d410 RMSE then becomes
2.68 km on DGRtm and 3.78 km on SPECFEM3D.
The PR ray estimates at both horizons and the upstream d660 estimates
are unchanged. Switching only the PR's reference from receiver to bottom
changes the four PR ray RMS errors by at most 0.022 km here.

The ray profiles and the depth changes answer different questions.
With PR receiver timing, the median raw flat peaks are 6.25 and 5.75 km
shallow on DGRtm and 7.25 and 6.75 km shallow on SPECFEM3D. Registration
uses the whole signed lobe to measure the change relative to that flat
profile.

![Sections across the two anomalies at the closest sampled northings](sections.png)

## Move just one interface

Eight additional SPECFEM3D simulations change only one physical interface
in each run. The source, side and bottom boundary fields, material jumps
and receiver clocks are unchanged. For each pair of north and south
illuminations we estimate **both** surfaces. No information about which
interface moved is supplied to the inversion. The prescribed amplitude
is 14 km at d410 and 16 km at d660, in either direction.

Each entry is the **RMSE of the moving interface / RMS of apparent relief
on the stationary interface**, both in km on the original 83 cells. The
last column gives the signed kernel's amplitude slope on the moving layer.

| Perturbation | Upstream ray | PR ray | PR ray + PSF | Signed kernel | Slope |
|---|---:|---:|---:|---:|---:|
| d410 deeper | 0.63 / 0.05 | 0.93 / 0.04 | 0.46 / 0.36 | 0.71 / 0.88 | 0.922 |
| d410 shallower | 0.42 / 0.00 | 1.04 / 0.33 | 0.54 / 0.45 | 0.74 / 0.89 | 0.949 |
| d660 deeper | 8.67 / 0.61 | 1.37 / 0.26 | 0.56 / 0.03 | 0.43 / 0.82 | 0.967 |
| d660 shallower | 9.11 / 1.61 | 1.23 / 1.72 | 0.78 / 1.15 | 1.21 / 0.55 | 0.935 |

The signed kernel recovers the displacement sign in all four controls.
Some energy leaks into the stationary interface. The PSF fit has the
smallest leakage for the deeper d660 case, whereas the signed kernel
has the smallest leakage for the shallower d660 case. These checks
isolate displacement sensitivity from the sign of the velocity jump.
The full 3-D adjoint is tested separately in the two-interface comparison.

## Independent predictions

The only training directions are northward and southward propagation. For each method,
interpolate the same 83 samples linearly, tapering with zero knots on the
receiver-box perimeter at ±560 km east and ±480 km north. Run the **other**
three-dimensional elastic solver on the resulting model with an unused
incident plane wave. The first row fits SPECFEM3D observations and predicts
DGRtm. The other rows fit DGRtm observations and predict SPECFEM3D.
The last two tests also change the station layout. No held-out observations
enter the map interpolation, damping or iteration count.

![Fraction of independent lateral RF energy predicted after station mean removal](blind.png)

For this table, remove the station mean at each lag separately in the
observed and predicted RF changes. Report 100 × (1 − squared error / observed
energy) for 20–90 s. A common pulse across the array cannot earn a positive
score. The figure also shows ±10 s windows about the model-predicted Ps
lags. Whiskers describe sensitivity to 320 km geographic blocks. They
do not provide formal confidence intervals.

| Test | Upstream ray | PR ray | PR ray + PSF | Signed kernel | 3-D adjoint |
|---|---:|---:|---:|---:|---:|
| NE, tested by DGRtm | 33.7 | 94.4 | 95.6 | 96.2 | 96.3 |
| NE, tested by SPECFEM3D | 31.7 | 96.5 | 95.3 | 94.6 | 95.7 |
| SE, tested by SPECFEM3D | 34.2 | 97.1 | 96.1 | 94.7 | 96.8 |
| SW, USArray geometry | 32.2 | 96.3 | 95.1 | 94.7 | 95.6 |
| W, USArray geometry | 23.2 | 95.0 | 93.9 | 95.0 | 94.0 |

Scores use receivers with both planar Ps conversion points inside the
comparison rectangle. That gives 63 stations for NE, 70 for SE and 44 and 37
for the two western layouts. Both conversion windows are fully recorded at
these stations. [Prediction metrics](prediction.csv) include the entire
array as a separate sensitivity check. NE and SE propagation slownesses
are (0.027, 0.036) and (0.044, −0.033) s/km in east/north coordinates.
The western tests use all 72 stations of each geometry before the same
interior check.

Every interior trace covers at least 80 s after the predicted direct P.
The 20–90 s metric uses a zero-padded RF Fourier transform. Some raw
records end between P+80 and P+90 s. Trimming the comparison to 20–80 s
changes the scores by at most 0.62 percentage points.
Restricting the 20–90 s comparison to stations recorded through P+90 s
changes them by at most 6.31 points. The CSV
reports both checks on its full-window interior rows.

## Which operators were exercised

* **Upstream ray** uses [master at b4f2ca3](https://github.com/mspass-team/parallel_pwmig/tree/b4f2ca3b8d4e51276f629a35a062c6642d900f37),
  the executable base of this PR. The separate main branch at
  [5d6d70d](https://github.com/mspass-team/parallel_pwmig/tree/5d6d70d29be90473e8f8ac13286381bd8af4b9e0)
  contains only a README. Build-only compatibility adjustments on the
  upstream checkout left the migration sources unchanged.
* **PR ray** uses [183fe4f](https://github.com/mspass-team/parallel_pwmig/tree/183fe4fd88c341e5cc2f71b1bc579448fd79d1cd)
  immediately before the kernel reducer. Both native builds use the same
  receiver functions, native plane-wave stacks and one-seismogram migration
  in a common replay driver. Upstream uses its bottom clock and the PR uses
  receiver timing. Each event has 195 apertures with a 205 km cutoff,
  a 3 × 3 residual slowness grid spaced by 0.014 s/km, 1,755 accepted paths
  and GRT amplitude weights. Sum numerators and denominators across the
  two directions before dividing. Register the signed flat profile within
  ±20 km of its largest absolute peak to the rough profile over ±30 km of
  displacement. The flat peak search is ±35 km about each reference.
* **PR ray + PSF** uses that same native PR build and its existing
  [point-spread fit](../depth_psf.md). Re-migrate an independent layered
  FK library. Shift one horizon at a time from −30 to +30 km in 5 km
  increments, fit each profile within ±40 km and subtract fitted flat depth
  from fitted rough depth. No fit reached the edge of the template library.
* **Signed kernel** uses the [coupled sparse solver](../kernel_migration.md).
  Centered ±0.25 km perturbations of the layered SPECFEM FK model give
  signed RF derivatives. Distribute each derivative over a 40 km lattice
  about the converted S pierce point using normalized positive-part
  (1 − r²/R²)² weights, with R = √(depth × local Vs / geometric-mean
  frequency). Fit all boundary columns jointly with damping 0.30 times the
  square root of median positive illumination. This approximation is
  separate from the full elastic adjoint.
* **3-D adjoint** uses the [full-field reducer](../adjoint_migration.md)
  and the exact transpose of the two-component discrete RF derivative.
  The DGRtm reverse propagates all three velocity components and returns
  signed derivatives for each interface vertex and each material cell.
  For this known-velocity comparison, vary only the 1,426 interior depth
  coefficients. Three preconditioned conjugate-gradient least-squares steps
  start at the flat model. Apply a horizontal Gaussian preconditioner with
  standard deviation 80 km, separately per surface. Compute each full
  search-direction response by symmetric elastic forward probes capped at
  ±250 m and the RF tangent. Fit step lengths to training RF changes only.
  No Gaussian anomaly centers, widths or polarities enter this inverse.

The current PR native code reproduced all 120 arrays from the earlier
PR checkpoint byte for byte. This replay included all eight ray images
and both 26-input point-spread calculations.

<details>
<summary>Reproduce the fixed three-step depth solve with elastic callbacks</summary>

Use NumPy as `np`. Each entry of `observed` is a signed RF change from one
training direction. For `adjoint(k, residual)`, back-propagate the
receiver dual of the negative residual from the flat model, call
`adjoint_terms` on each event gradient and merge the results. The
merged depth field equals the transpose applied to the residual. Apply
the 80 km Gaussian filter to that field with the inactive boundary set
to zero before and after smoothing. For `response(k, probe)`, evaluate
the two elastic models with opposite depth changes in meters and pass
half their velocity difference to the flat RF tangent. Return one array
per event. Both callbacks keep the same reference operator throughout.
The iteration number is only for caching.

```python
def depth_steps(observed, adjoint, response, smooth, steps=3):
    residual = {key: data.copy() for key, data in observed.items()}
    model, direction, gamma = 0.0, 0.0, None
    for k in range(steps):
        terms = adjoint(k, residual)
        g = terms.rhs.depth
        z = smooth(g, terms.depth_mask)
        new_gamma = np.vdot(g, z)
        if not np.any(g):
            break
        if not (np.isfinite(new_gamma) and new_gamma > 0):
            raise ValueError("Check the depth mask and preconditioner")
        beta = 0.0 if gamma is None else new_gamma / gamma
        direction = z + beta * direction
        gamma = new_gamma
        probe = 250.0 * direction / np.max(abs(direction))
        y = response(k, probe)
        cross = sum(np.vdot(residual[e], y[e]) for e in residual)
        norm2 = sum(np.vdot(y[e], y[e]) for e in residual)
        dual = np.vdot(g, probe)
        tolerance = 0.005 * max(abs(dual), abs(cross))
        if not (norm2 > 0 and cross > 0 and abs(dual - cross) < tolerance):
            raise ValueError("Verify the signed adjoint and forward actions")
        alpha = cross / norm2
        model = model + alpha * probe
        residual = {e: residual[e] - alpha * y[e] for e in residual}
        yield model, residual
```

This experiment uses early stopping with a fixed iteration count.
Two Dask worker processes replayed all six updates from the archived
elastic solves. The largest coordinate difference was below 2 × 10⁻¹² m.
The separate `solve_adjoint_update` helper supports a converged joint
solve with a quadratic prior and a supplied linear normal operator.

</details>

## Geometry, measurement and independent checks

Both solvers use a 2,400 × 1,800 × 910 km Cartesian box. Interfaces at
410 and 660 km have Gaussian depth changes +14 and −16 km at (−200, +140)
and (+210, −160) km, each with 300 km standard deviation. A separable
cosine-squared taper begins at |E| = 750 km and |N| = 650 km and vanishes
on the perimeter. Scores use the continuous generating surface over
|E| ≤ 400 km and |N| ≤ 320 km. The 15 × 13 training receivers span an
80 km lattice offset 3 km east and 7 km north.

| Depth range (km) | Density (kg/m³) | Vp (km/s) | Vs (km/s) |
|---|---:|---:|---:|
| 0–410 | 3500 | 8.50 | 4.65 |
| 410–660 | 3850 | 9.20 | 5.05 |
| 660–910 | 4300 | 10.20 | 5.60 |

DGRtm uses 32 × 24 × 50 degree-three elements with 22/14/14 cells
vertically, a 0.25 s macro step and three RK4 substeps. SPECFEM3D Cartesian
uses 40 × 30 × 42 degree-four elements, 18/12/12 vertically, 0.125 s
steps and an FK incident-boundary Ricker input. The FK field supplies
the boundary. The waveforms at receivers come from the full 3-D solvers.
The SPECFEM3D Cartesian build uses revision `c67d3ae7`, FP64 and a
velocity Ricker source. The FK inverse transform uses the 0.125 s
integrator step for its 0.5 s injection table. Dividing velocities by
four restores the prescribed input units. The incident P pulse peaks at 0.09 Hz and
110 s at bottom center. Training slowness magnitude is 0.045 s/km.

Use 0–310 s velocity at 0.5 s intervals. Transform up/east/north to SV/L
using the free-surface operator for the incident slowness. Use the same
1,242-point FFT, denominator power plus 1% of each flat L peak power and
a half-open 0.064–0.120 Hz band. No fitted phase or amplitude alignment.
Within each forward solver the flat and perturbed observations share the
flat denominator stabilization. The 3-D inverse always uses the DGRtm flat
reference and its tangent, including when fitting the SPECFEM3D difference.
Kernels use rough-minus-flat RFs at 20–90 s. Ray methods use the corresponding
individual RFs, with flat and rough images compared in depth. This test
holds the RF measurement fixed throughout. It does not compare sparse
deconvolution algorithms.

Independent random perturbations of both surfaces and of log density,
Vp and Vs on this grid gave relative objective derivative errors
7.27e-07 and 1.98e-06 at the smaller step. The largest aggregate
directional dot-product discrepancy over the six training steps was
2.54e-05. In a separate check, four single-interface SPECFEM FK models
used an increase or decrease in impedance at each target depth. All 83
cells in each PR ray image had the sign predicted by continuity of
displacement and traction at that interface. Conversion polarity and the sign of a depth
increment measure different properties.

A separate compact-kernel test predicts the held-out NE RFs directly with
the layered operator. On 182 fully supported receivers the lateral gains
were 82.2% (DGRtm) and
78.7% (SPECFEM3D). Each exceeded all
49 training-station permutations, each re-fitted before prediction.
These numbers have a different aperture and predictor from the nonlinear
cross-solver checks above.

## Interpretation limits

The comparison measures relief relative to known reference interfaces.
It does not establish absolute depths in field data. The ray grid is
spherical, whereas the two elastic boxes are Cartesian. Band-limited
interference and the depth dependence of GRT amplitudes also affect
absolute peak depth. The regular-array simulation has prescribed
velocities and no added noise. Grid dispersion, velocity error and real
noise can change the ranking. The DGRtm-based inverse shares its
propagator with the DGRtm-generated training example. The SPECFEM3D
training case and cross-solver predictions provide independent checks.

[Common map samples](grid.csv) · [Spatial and amplitude metrics](metrics.csv) · [All prediction metrics](prediction.csv)
