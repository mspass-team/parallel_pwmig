# Absolute depth and the finite receiver aperture

A flat discontinuity is a useful phase and polarity check. Its migrated response combines contributions from the entire illuminated layer. Even in a linear experiment with forward operator F and migration M, a point response is one column of MF, while the layer response sums many columns with incidence-dependent amplitudes. A depth offset measured on one flat layer can change with dip, the neighboring phases and the receiver aperture. These images use the original depth coordinates throughout.

## Phase first

The plane-wave construction follows [Poppeliers and Pavlis (2003)](https://doi.org/10.1029/2001JB000216). At a candidate conversion point x the signed delay relative to direct P at receiver r is

    τ(x,r) = T_P(x) + T_S(x → r) − T_P(r).

For a flat, horizontally layered medium and matching horizontal slowness p, this reduces to the depth integral of qS − qP, where q = sqrt(v⁻² − |p|²). The spherical integral uses the local horizontal slowness at radius R − z. A Cartesian simulation requires the Cartesian phase and conversion coordinates. The S characteristic follows the incident slowness plus each residual. The direct P reference only uses the incident field. For a fixed branch, a clock error δt moves the flat arrival by approximately δt / (qS − qP).

In the elastic Born approximation the scattered field solves L₀ δu = −δL u₀. Signed conversion radiation and receiver projections multiply the predicted phases. [Bostock, Rondenay and Shragge (2001)](https://doi.org/10.1029/2001JB000330) derive the weak-volume scattering formulation. [Bostock (2002)](https://doi.org/10.1046/j.1365-246X.2002.01687.x) treats weak surfaces with a Kirchhoff approximation. A depth change of a known jump has a different sensitivity from a change in reflectivity. This implementation images signed amplitudes. It estimates neither jump depths nor material parameters.

## Two separate corrections

**Accumulation.** With a signed ray pulse K, GRT weight G, solid angle Ω and positive beam reliability b, the local matched image uses

    numerator    = Σ Ω G b ⟨K, d⟩
    illumination = Σ Ω G b ⟨K, K⟩.

The ordinary point sampler has unit pulse energy. Apply the same support mask and grid interpolation to both quantities before division. The legacy solid-angle normalization retains a depth-dependent GRT gain. That gain can move a broad peak even when its predicted phase is correct. The matched quotient removes the gain of the sampled response. It cannot remove the off-diagonal coupling between rays. For a derivation of the high-frequency inversion weights see [Miller, Oristaglio and Beylkin (1987)](https://doi.org/10.1190/1.1442364).

**Angular resolution.** P-aligned receivers at offsets x sample the complex steering columns Aⱼₖ = exp(−2πif xⱼ·δpₖ). Ordinary residual stacks can image the same arrival repeatedly on different S branches. Two optional treatments keep all measured residuals.

* The aperture power response estimates nonnegative beam reliability under an incoherent mixture of plane waves and white receiver noise. It averages the native shifted aperture over time. Continuous steering approximates sample-rounded native delays.
* For a constant, fully recorded aperture, the signed decomposition solves (A* W A + λI)c = A* W d directly on the three-component receiver samples at each frequency. W contains normalized native station weights. Identical columns share the observable coefficient. The optional station holdout selector estimates λ from prediction errors at omitted receivers, before migration. Small λ can amplify poorly determined angular modes. Different λ values also change amplitude recovery.

The station fit avoids treating shared receivers as independent observations within one aperture. It does not whiten overlapping pseudostations across the array. A full least-squares image would also need the paired propagation and measurement adjoints and the covariance between apertures. [Nemeth, Wu and Schuster (1999)](https://doi.org/10.1190/1.1444517) and [Dai and Schuster (2013)](https://doi.org/10.1190/geo2012-0377.1) motivate this distinction between migration and inversion. The current implementation retains native ray migration. See [controls and examples](../../design/pwmig.rst) for parameter files and the station holdout call.

## Two independent elastic simulations

Both solvers used the same north incidence, 195 receiver coordinates, 1,755 residual paths and a flat layered background for ray tracing. The forward models include a flat control and the [same prescribed relief](README.md). The two velocity triples are (8.5, 9.2, 10.2) and (4.65, 5.05, 5.6) km/s for P and S, with reference boundaries at 410 and 660 km. Horizontal P slowness has magnitude 0.045 s/km. A 205 km receiver cutoff and a 3 by 3 residual grid at 0.014 s/km spacing are fixed. The computation uses refined DGRtm and SPECFEM3D waveforms, Cartesian differential phase and conversion coordinates carried by the native traced-ray interface. These particular waveforms have no added noise.

The band RF is the signed SV/L measurement at 0.064–0.120 Hz. In the spike columns the [MsPASS measurement example](https://github.com/mspass-team/mspass/blob/8d0af2cced20a0f129fa151fba0f0a3096e0fca1/docs/source/user_manual/deconvolution.rst#interpreting-overlapping-conversions) uses each gather's own longitudinal power and water level to predict the finite-band response of an impulse. Sparse coefficients can occur on **every** measured time sample from −30 through +120 s. The normalized L1 penalty is 0.02. A 0.125 Hz Ricker pulse shapes the coefficients before imaging. The recovered signal depends on the sparsity assumption. Shaping adds no measured frequencies. The inversion receives no target depth, interface curve, flat reference waveform or depth correction.

![Signed east–west sections and vertical profiles across the undulating boundaries](rough-sections.png)

![Same acquisition and processing with flat boundaries](flat-sections.png)

Colors and profile curves use one scale per column across both depths and both solvers in each figure. The scale appears above each column. Different normalizations give the image amplitudes different units. The scale factors affect display only. The positive peak is measured on the original signed profile within ±40 km of the nominal depth and interpolated with its two neighbors. The prescribed surfaces enter only the scores and the black overlays. The independent flat run supplies the reference for the change in peak depth.

| Solver | Boundary | Flat RMSE, km | Undulating RMSE, km | Change in depth RMSE, km | Recovered slope |
| --- | --- | ---: | ---: | ---: | ---: |
| DGRtm | d410 | 0.25 | 0.56 | 0.41 | 0.92 |
| DGRtm | d660 | 0.63 | 1.35 | 0.76 | 0.95 |
| SPECFEM3D | d410 | 0.07 | 0.42 | 0.41 | 0.97 |
| SPECFEM3D | d660 | 0.12 | 0.84 | 0.73 | 0.96 |

The table uses spike RFs with positive aperture weighting and a 0.05 reliability floor. All four cases have positive sign at all 83 evaluated boundary points. The slope regresses the recovered undulating depth against prescribed depth. Changing the normalized L1 penalty from 0.01 to 0.04 kept the undulating RMSE below 1.4 km for these four cases. With the same spike RFs and signed plane coefficients at λ = 0.05, undulating RMSE was 1.14 / 1.54 km for DGRtm and 1.09 / 1.07 km for SPECFEM3D.

These are sub-sample localization errors on a 5 km image grid, conditional on the known background and isolated acquisition. They do not establish sub-kilometer resolution. The central lobe, sidelobes, polarity, independent illumination and noise sensitivity all matter for interpreting a field image. [Liu and Pavlis (2013)](https://doi.org/10.1093/gji/ggs088) discuss complementary tests of resolution and reliability for converted waves.
