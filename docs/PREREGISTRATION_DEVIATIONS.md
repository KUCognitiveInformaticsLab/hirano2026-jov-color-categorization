# Deviations from the preregistrations

This document lists the differences between the three preregistrations and the paper. It was compiled after the paper was accepted. The preregistrations themselves are unchanged.

| Study | Preregistration |
|---|---|
| Laboratory experiment | https://osf.io/tsnhr/ |
| Online1 (Appendix D) | https://osf.io/h3n9e/ |
| Online2 (Appendix D) | https://osf.io/c4fa6/ |

The registered tests that the paper does not report were run for this document:

| Script | Output |
|---|---|
| `analysis/main/additional/registered_tests.py` | `analysis/main/additional/output/report_registered_tests.txt` |
| `online/online1/analysis/registered_tests.py` | `online/online1/analysis/output/report_registered_tests.txt` |

## 1. Laboratory experiment

| Item | Registered | Paper |
|---|---|---|
| Boundary estimation | Bayesian logistic fit (uniform prior on the threshold, half-normal prior on the slope, MCMC) | Penalized maximum-likelihood logistic fit; thresholds outside the presented range set to its nearest end |
| Third response category | Excluded from the fit of each target | Kept, and combined with "achromatic" |
| Object vs control | Variance averaged over the six hue axes; four tests, α = .0125; 4,000 bootstrap samples including the posteriors | SD on each hue axis (24 tests, α = .0021), and the mean SD over hue axes (four tests, α = .0125); 10,000 bootstrap samples |
| Daylight direction | 70° and 250° together vs the other four axes, over all objects, α = .05. No significant difference was expected | 253° (nominal 250°) vs the other five axes, for each object condition, α = .01 |
| Stimuli that maximize individual differences | Planned as an exploratory estimation | Not reported as a separate analysis; the SD of every condition is shown in Figure 8 |
| Data collection | 7 November to 4 December 2024 | The last session was on 5 December 2024 |

**Analyses that were not registered:** the test of 253° alone, the within-observer error and its comparison with the between-observer SD (Table 3), the relation to the reported colors of the original photographs, the partial correlations given the control, and the regression of the correlations on hue difference. The correlations across objects and across hue axes were registered as exploratory, without a specified method.

**Results of the registered tests**
- **Object vs control:** the variance was larger than for the control for all four real objects (no bootstrap sample in the opposite direction out of 4,000). This agrees with the paper.
- **Daylight direction:** the variance at 70° and 250° was larger than on the other axes (one-sided bootstrap p = .016 over all five conditions; p = .029 over the four real objects). This differs from the registered expectation of no significant difference. The difference depended largely on the Dress: without it, p = .17 (this last test was not registered). The paper accordingly suggests a larger individual difference along the daylight axis for the Dress only.
- The registration leaves some choices open, such as the range of the threshold prior and the normalization. The choices made here are listed at the top of the script.

## 2. Online1

| Item | Registered | Conducted / paper |
|---|---|---|
| Main hypothesis (H0) | Category retention after hue rotation is higher for the Shoe than for the Dress | Not reported in the paper; result below |
| H1, H2 | Shoe retention above 8 %; Dress retention below 90 % | Not reported in the paper; result below |
| H3 (exploratory) | φ coefficient between two binary responses at 0° | Spearman ρ between three-level coded responses |
| Presentation order | Dress 0°, Shoe 0°, Dress 90°, Shoe 90°, Dress 180°, Shoe 180°, Dress 270°, Shoe 270° | Dress 0°, Shoe 0°, Dress 180°, Shoe 180°, Dress 270°, Shoe 90°, Dress 90°, Shoe 270° (the same for all respondents) |
| Exclusion criteria | Failed attention check; response time under 3 s; withdrawal of consent | The survey contained no attention check and recorded no response times, so the first two criteria could not be applied |
| Self-reported color-vision deficiency | Named as an exclusion criterion in one section and as not a criterion in another | Not asked |
| Question on noticing the manipulation | Planned | Not included in the survey |
| Color-vision screen | One of three plates per respondent; not an exclusion criterion | All three plates in one image; the 35 respondents who did not pass were excluded from the primary sample |
| Free text given with "Other" | No coding planned | Coded into the three categories where possible (`online1_coding.py`) |
| Baseline × rotation test on the Dress categories (χ²) | Supplementary analysis | Not reported; the test assumes independent samples, whereas each respondent answered every image |

**Analyses that were not registered:** the Spearman correlations between the responses to the original and the rotated images, which are the main Online1 result in the paper. They are exploratory.

**Presentation order.** The order differed from the registration without a specific intention.
- **Comparison of the two objects (H0):** the change is unlikely to matter. In both orders the original images came first, Dress and Shoe alternated, and the rotated images took positions 3, 5 and 7 (Dress) and 4, 6 and 8 (Shoe).
- **Differences between rotation angles:** these cannot be separated from the position in the sequence. This limitation applies to the registered order as well.

**Results of the registered tests** (all 400 respondents, responses as chosen)
- **H0:** supported. Retention was 79.9 % for the Shoe and 43.0 % for the Dress, difference 36.9 points, 95 % CI [31.7, 42.1], t(399) = 14.03, p < .0001, d_z = 0.70. The Shoe was higher at each of the three angles (McNemar tests, all p < .0001).
- **H1, H2:** supported at each angle (all p < .0001).
- **H3:** φ = .18, p = .0003.
- The conclusions are the same for the 365 screen-passing respondents and after coding the free text.

## 3. Online2

| Item | Registered | Paper |
|---|---|---|
| Correlations across hue axes | Not planned. Additional association tests were to be identified as exploratory, with their multiplicity treatment | Reported without this label. They are exploratory, and their confidence intervals are not adjusted for multiplicity |
| Correlation between the original image and the 253° stimulus | Cross-tabulation only | Cross-tabulation and Spearman ρ; the ρ is exploratory |
| Color-vision screen | The answer must equal 247351 | Two respondents who gave the same digits in another format were also accepted (stated in the paper) |
| Attention check | An instructed-response item was an eligibility criterion | The survey contained no such item, so this criterion could not be applied |
| Device type | To be recorded | Not recorded |
| Cross-tabulations with the original image | For each of the six stimuli | For the 253° stimulus only |
| All respondents regardless of the screen | Sensitivity analysis | Not reported in the paper; see `online/online2/analysis/output/` |
| Fixed order of images and options | To be stated as a limitation | Not stated in the paper. The order was the same for all respondents, so effects of order cannot be separated from effects of the stimulus |
