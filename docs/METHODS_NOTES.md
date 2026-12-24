# Methods notes: conventions used in the code

The Method section of the paper is the primary description. These notes give the conventions needed to read and re-run the code. Paths are relative to `analysis/main/`.

## 1. Labels in code and paper

| | Code / data | Paper |
|---|---|---|
| Objects | `dress`, `shoe`, `plate`, `chair`, `control` | Dress, Shoe, plate, chair, control |
| Hue axes | nominal 0, 70, 120, 180, 250, 300 | measured 0°, 72°, 119°, 180°, 253°, 299° |
| Chroma shift | `alpha` −25 … +25 (step 5) | −5 … +5 (`alpha / 5`) |
| Hue axes of the original photographs | Dress `250`, Shoe `180` | Dress 253°, Shoe 180° |
| Quasi-original stimuli | Dress `250`, `alpha = 10`; Shoe `180`, `alpha = 15` | Dress 253°, +2; Shoe 180°, +3 |

**Measured hue angle.** This is the direction of the first singular vector of the (u\*, v\*) coordinates of the 22 control patches of an axis (11 chroma-shift levels, lighter and darker targets) (`Fig_MonitorGamut_PolarPlot.py`, Appendix A).

## 2. Stimulus axis

**Signed chroma.** C\*_θ is the signed position along hue axis θ:
- positive = toward the nominal hue;
- negative = toward the opposite hue;
- 0 = achromatic.

**Nominal design.** The lighter target is at C\*_θ = 15 + alpha and the darker target at −15 + alpha. This holds under the sRGB / D65 assumption used for stimulus generation.

**Measured values.**
- The display was run in native-gamut mode. All 132 control patches (6 hues × 11 levels × 2 targets) were measured with a CS-160.
- One chroma-shift level corresponds to 5.22 ± 0.62 measured C\* units.
- The measured tables (paper Tables 5 and 6, rounded to 0.1) are in `config.py` as `_CS160_LIGHTER[hue]` and `_CS160_DARKER[hue]`, indexed by `alpha`.
- `additional/common_axis.py` recomputes them from `data/monitor_calibration/`.

**Same lookup for every object.** Each trial's chroma shift is converted to measured C\*_θ with this control-patch lookup, for every object condition (`config.build_alpha_to_chroma_maps()`).

## 3. Responses

**Raw responses.** `Answer_light` and `Answer_dark` are −1 = positive color (left option), 0 = achromatic (middle), +1 = negative color (right option). The analyses use `rating = −Answer`.

**Binarization** (`Fig_CSP_DistributionAndSTD._load_trial_data`; the same rule in `additional/estimator.py`):
- **Lighter target:** y = 1 if rating = +1 (positive color), else 0.
- **Darker target:** y = 1 if rating ≠ −1 (anything but negative color), else 0.

## 4. Boundary estimation

Implemented in `Fig_CSP_DistributionAndSTD.fit_psychometric_dc()`.

**The fit.**
- Each participant × object × hue × target has 33 trials (11 levels × 3 repetitions).
- `sklearn.linear_model.LogisticRegression(C=1)` is fitted to y against the measured C\*_θ of that target.
- The boundary is the 50 % point, −intercept / slope.

**Clamping.**
- A 50 % point outside the presented range of the target is set to the nearest end of the range.
- If all 33 responses are identical, no function is fitted. The boundary is set to the end of the range consistent with the responses, and the slope is stored as NaN.

**The midpoint.**
- C\*_mid = (C\*_L + C\*_D) / 2 (`config.build_csp_dc_dict()`).
- Its possible range is [(L_min + D_min) / 2, (L_max + D_max) / 2]: [−26.05, 27.5] for Dress 253° and [−25.1, 25.1] for Shoe 180°. These are the dotted limits in Figure 9.
- Values equal to a range end are clamped, not estimated.

**Derived files.** `Fig_CSP_DistributionAndSTD.py` writes `data/main/derived/border_*_dc.csv`, which most later scripts read. Re-run it first after changing the estimator.

## 5. Statistics

| Quantity | Implementation | Resampling |
|---|---|---|
| Between-observer SD | Sample SD (`ddof = 1`) of the 27 midpoints | — |
| Object vs control (Table 2) | d = SD_object − SD_control | 10,000 bootstrap samples of observers, all conditions resampled jointly; two-sided p; Bonferroni α = .05/24 per axis, .05/4 pooled |
| Daylight axis | SD at 253° minus the mean, and minus the maximum, of the other five axes | 10,000; one-sided |
| Within-observer error (Table 3) | SE_i = bootstrap SD of an observer's midpoint after resampling the 3 repetitions within each level; SE_RMS = √mean(SE_i²) | 2,000 per observer and condition |
| Correlations | Spearman ρ across observers; averages in Fisher z | 2,000 bootstrap samples of observers; percentile CI |
| Correlation vs hue difference | Regression on the circular difference of the measured angles, per 90° | 2,000 |

**Seeds.** Every resampling uses a fixed seed: `RANDOM_SEED = 42` in `config.py` for the scripts in `analysis/main/`, and a generator defined at the top of each script in `additional/`. Re-running in the same environment gives the same numbers.
- `Fig_IndividualDiff_WithinHue.py` and `Fig_IndividualDiff_WithinObject.py` set the seed again just before the bootstrap.
- The CI of the across-hue correlation quoted in the paper (0.440, 95 % CI 0.295–0.577) is from `output/IndividualDiff_WithinObject/correlation_summary.txt`.
- `additional/paper_numbers.py` resamples with its own sequence and prints 0.294–0.577 for the same quantity.

**Participants.** The demographics in the paper (16 men, 14 women, mean age 21.7) describe all 30 people tested. `additional/paper_numbers.py` also prints those of the 27 analyzed participants.

## 6. Colorimetry

- **Stimulus generation:** colour-science 0.4.1; sRGB (IEC 61966-2-1); D65 white; CIE 1976 L\*u\*v\*; out-of-gamut values clipped to [0, 255]. See `stimuli/code/README.md`.
- **Measurements:** CIELUV computed from the CS-160 XYZ values. The reference chromaticity is that of the measured achromatic patches (u′ₙ = 0.1974, v′ₙ = 0.4640), and the reference luminance is the measured white (Yₙ = 207.5 cd/m²).
- **Display:** EIZO ColorEdge CS2740, native-gamut mode. The primaries, white and gamma are in paper Table 1 (`additional/monitor_model.py`).

## 7. Running single scripts

- Run each script from its own folder. Some import modules from the same folder (`config`, `estimator`).
- All paths are defined relative to the repository root, in `config.py` or at the top of each script.
- Do not edit `data/main/raw/`. `alpha` and the hue keys are used in file names and lookups.
