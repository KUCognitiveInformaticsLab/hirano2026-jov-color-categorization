# Online studies (paper Appendix D)

Two online color-name surveys run on Yahoo! Crowdsourcing (Japan). Each study folder contains `data/`, `analysis/` (scripts and `output/`) and `figures/`.

| | Online1 | Online2 |
|---|---|---|
| Preregistration | https://osf.io/h3n9e/ | https://osf.io/c4fa6/ |
| Respondents | 400 | 400 |
| Primary sample | 365 (passed the color-vision screen) | 368 (passed the color-vision screen) |
| Images | The original #TheDress and #TheShoe photographs, rotated in hue by 0°, 90°, 180° and 270° in CIELUV | The original Dress image on black, and the six Dress stimuli of the laboratory experiment at chroma shift +2 |
| Task | For each image, one of three color-pair names, or Other with free text | The same |

All respondents are in the data files. The scripts apply the color-vision screen and report results for the primary sample.

## Response color types

| Type (paper) | Meaning | Online1 | Online2 code |
|---|---|---|---|
| Darker-region chromatic (DRC) | The lighter region is named white, e.g. White–Gold | option index `LIGHT_ANCHORED_POS[object]` (Dress 0, Shoe 1) | `WC` |
| Opposing chromatic (BC) | Both regions chromatic, in opposite hues, e.g. Blue–Gold | option index 2 | `CC` |
| Lighter-region chromatic (LRC) | The darker region is named black or gray, e.g. Blue–Black | the remaining index | `CD` |
| Both achromatic (BA) | Only from coded free text | — | `AA` |
| Other | Free text not assigned to a type | index −1 | `OTHER` |
| Not a color answer | Free text that names no colors; dropped from the denominators | — | `EXCLUDED` |

For correlations the types are coded DRC −1, BC 0, LRC +1, and Other is dropped pairwise. Confidence intervals are percentile intervals over 2,000 bootstrap resamples of respondents.

## Online1 (`online1/`)

**`data/responses.csv`:** one row per respondent.

| Column | Meaning |
|---|---|
| `participant_id` | Study code, 1–400 |
| `ishihara_raw_response` | Digits typed for the screening image (plates 24, 73 and 51 side by side), verbatim |
| `<object>_rot<angle>_response` | The chosen color-pair name (English label; see `CATEGORY_LABELS_EN` in `analysis/online1_coding.py`) or `Other` |
| `<object>_rot<angle>_other_text_ja` | Free text given with Other, verbatim (Japanese) |

**Analysis:** `analysis/online1_coding.py` holds the screening rule, the option order of each image and the coding of the free text. Run:

```bash
cd online1/analysis && python online1_analysis.py   # -> output/ (report.txt and CSV tables)
cd ../figures && python online1_figures.py           # Figures D.1, D.2 -> output/ (D.1 needs pdfjam, part of TeX Live)
```

## Online2 (`online2/`)

**Data:**

| File | Content |
|---|---|
| `data/participants.csv` | `participant_id` (study code) and `screen_answer` (digits typed for the screening image, verbatim) |
| `data/responses.csv` | One row per respondent × image (7 images). `stimulus_id` = `original` or `h<hue>` (nominal hue); `hue_deg` = measured hue angle; `option` = code of the chosen option; `other_text` = free text given with Other; `coded` = response after coding the free text |
| `materials/questions.csv` | Question and option labels as presented (Japanese) |

**Analysis** (Online2 uses the Online1 output and `data/main/participants.csv`, so run Online1 first):

```bash
cd online2/analysis && python online2_analysis.py   # -> output/ (report.txt and CSV tables)
cd ../figures && python online2_figures.py           # Figures D.3-D.5 -> output/
```

Image thumbnails in Figures D.1, D.3 and D.4 are drawn only if the images are in `online/<study>/stimuli/`. They are not included.
