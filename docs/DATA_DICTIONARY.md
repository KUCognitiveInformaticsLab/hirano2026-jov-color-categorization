# Data dictionary

The conventions used throughout:
- **Hue keys** are nominal angles (0, 70, 120, 180, 250, 300). The paper reports the measured angles (0°, 72°, 119°, 180°, 253°, 299°).
- **`alpha`** is the internal chroma-shift value (−25 … +25, step 5). The paper's chroma shift is `alpha / 5`.
- **Object keys** are `dress`, `shoe`, `plate`, `chair` and `control`.

---

## 1. `data/main/raw/SubXXX.csv` and `data/main/raw_excluded/SubXXX.csv`: trial data, one file per participant

- `raw/` holds the 27 analyzed participants; `raw_excluded/` holds the 3 participants excluded by the color-vision screening (Sub125, Sub126, Sub128). The analyses read only `raw/`, and only the participants with `included = 1` in `participants.csv`.
- Each file was written by PsychoPy v2021.2.3 during the session and is unchanged except for the file name.
- Each file has 1020 rows:
  - **990 trials**: 5 objects × 6 hue axes × 11 chroma shifts × 3 repetitions.
  - **30 block-end rows** written by the outer PsychoPy loop, in which `alpha`, `Answer_light` and `Answer_dark` are empty. The analyses drop them (`Answer_light.notna() & Answer_dark.notna() & alpha.notna()`).
- Rows are in presentation order. The 30 blocks (object × hue) were presented in random order, and the 33 trials within each block were in random order.

### Stimulus and condition columns

These come from `experiment/object_position_setting.csv` and `experiment/alpha.xlsx`.

| Column | Meaning |
|---|---|
| `obje` | Object condition: `dress`, `shoe`, `plate`, `chair`, `control` |
| `hue` | Nominal hue axis in degrees: 0, 70, 120, 180, 250, 300 |
| `alpha` | Internal chroma shift: −25, −20, …, +25. **Chroma shift k = alpha / 5.** Nominal target chroma is C\*_θ = 15 + alpha for the lighter target and −15 + alpha for the darker target, before measurement (see METHODS_NOTES.md §2) |
| `width`, `height` | Size of the stimulus image, in PsychoPy `height` units (1 = screen height). The image is centred at (0, 0.1) |
| `x_L`, `y_L`, `r_L` | Position and size of the **lighter**-target marker (single circle), in `height` units. The marker is drawn at (x_L, y_L + 0.1) |
| `x_D`, `y_D`, `r_D` | The same for the **darker**-target marker (double circle) |
| `R1_L`, `G1_L`, `B1_L` | Color of the **positive** response option (left) for the lighter target, in PsychoPy `rgb` space (−1 … +1, where −1 is black and +1 is full output) |
| `R2_L`, `G2_L`, `B2_L` | Color of the **negative** (opposite-hue) option (right) for the lighter target |
| `R1_D` … `B2_D` | The same two options for the darker target |

Notes:
- Option colors have nominal C\* = 40 along the hue axis, at the mean lightness of the two targets. They were computed under the sRGB assumption.
- A few option values lie outside [−1, 1], for example `R2_D = −2.05` for the chair at hue 0, because the sRGB conversion fell outside the gamut. They are stored as passed to PsychoPy.
- The achromatic option (middle) was a symbol (a black circle with a white outline), not a color patch, so it has no columns.

### Response columns

| Column | Meaning |
|---|---|
| `Answer_light` | Final response for the lighter target: **−1 = positive color** (left option), **0 = achromatic** (middle), **+1 = negative color** (right option). This is the slider-marker position at the end of the trial. **Analyses use `rating = -Answer_light`** |
| `Answer_dark` | Same for the darker target |
| `key_select_light.keys`, `.rt` | Last key pressed for the lighter target (`q` = left / positive, `w` = middle / achromatic, `e` = right / negative) and its time in s from the onset of the response period. It matches `Answer_light` one-to-one |
| `key_select_dark.keys`, `.rt` | The same for the darker target (`j` / `k` / `l`) |
| `key_resp_2.keys`, `.rt` | Space-bar press that confirmed the answers and ended the trial, with its time |
| `key_resp.keys`, `.rt` | Space press on the block-instruction screen. Recorded on the first trial of each block |
| `key_resp_3.keys`, `.rt` | Space press on the target-position guide screen shown at the start of each block |

### Loop bookkeeping (PsychoPy)

| Column | Meaning |
|---|---|
| `object_hue.thisN`, `.thisTrialN`, `.thisRepN`, `.thisIndex` | Block counter (0–29) and the row of `object_position_setting.csv` used for the block |
| `trials.thisN`, `.thisTrialN`, `.thisRepN`, `.thisIndex` | Trial counter within the block (0–32), the repetition (0–2) and the row of `alpha.xlsx` |

### Session columns

| Column | Meaning |
|---|---|
| `participant` | Participant code (for example `Sub101`). It is the only identifier; no names are stored |
| `session` | Always `1` (for example `001`) |
| `date` | Session start time as written by PsychoPy (`YYYY_Mon_DD_HHMM`) |
| `expName` | `2024_10_Color3AFCタスク`, the name of the PsychoPy project ("タスク" means "task") |
| `psychopyVersion` | `2021.2.3` |
| `frameRate` | Not measured (`None`) |

---

## 2. `data/main/participants.csv`

One row for each of the 30 people tested.

| Column | Values |
|---|---|
| `SubID` | Participant code, matching the trial-data file name |
| `Age` | Years |
| `Gender` | `Male` / `Female` (self-reported) |
| `dress_type` | Colors reported verbally for the **original** #TheDress photograph, shown on a laptop before the experiment: `WG` = white-gold, `BK` = blue-black, `BB` = blue-brown |
| `shoe_type` | The same for #TheShoe: `TG` = gray-turquoise, `WP` = pink-white |
| `color_vision` | Ishihara screening (plates 1–15 and 38–32 of the 38-plate edition): `normal` = four or fewer plates misread; `abnormal` = five or more misread |
| `included` | `1` = analyzed (27 participants); `0` = excluded. `analysis/main/config.py` builds `SUB_LIST` from this column |
| `exclusion_reason` | Reason for exclusion (empty if included) |

For the 27 analyzed participants: Dress BK 20, WG 6, BB 1; Shoe TG 25, WP 2.

---

## 3. `data/main/derived/` — fitted boundaries

All four files are written by `analysis/main/Fig_CSP_DistributionAndSTD.py`. Each has one row per analyzed participant (index = `SubID`) and one column per condition, `<object>_<nominal hue>`, for example `dress_250`.

| File | Content |
|---|---|
| `border_light_dc.csv` | C\*_L: achromatic boundary of the **lighter** target, in measured signed C\*_θ units. It is the 50 % point of a logistic fit of P(positive-color response) |
| `border_dark_dc.csv` | C\*_D: boundary of the **darker** target. It is the 50 % point of P(response other than negative color) |
| `slope_light_dc.csv`, `slope_dark_dc.csv` | Logistic slope (log-odds per C\* unit). It is **empty (NaN) when all responses in the series were identical**, in which case no function was fitted and the boundary was set to the range end |

Notes:
- The midpoint used in the paper is C\*_mid = (border_light + border_dark) / 2, computed by `config.build_csp_dc_dict()`.
- Boundaries are clamped to the presented range of each target. The range comes from the lookup tables in `config.py` (`_CS160_LIGHTER`, `_CS160_DARKER`). For example, for hue 250 the lighter range is −9.8 … 43.5 and the darker range is −42.3 … 11.5. A value equal to a range end therefore means "clamped".

---

## 4. `data/monitor_calibration/`

These are measurements made with a Konica Minolta CS-160 of the EIZO ColorEdge CS2740 used in the experiment, in native-gamut mode. The values are in cd/m².

| File | Layout |
|---|---|
| `XYZ_measure_RGB255.xlsx` | Columns R, G, B (8-bit input), then X, Y, Z. It holds ramps of gray, R, G and B at 255, 192, 128, 64 and 0, followed by five repeated measurements of white (255, 255, 255) and their mean. These data give the primaries, gamma and black level (paper Table 1) |
| `XYZ_measure_control_stimulus.xlsx` | 11 blocks, one per `alpha` (labels `lighter-25` … `lighter+25`). Each block has one row per nominal hue. The left half is the lighter patch (R, G, B, X, Y, Z) and the right half is the darker patch. There are 132 measurements in total. The R = G = B patches (lighter target at alpha −15, darker target at alpha +15; identical across hues) define the reference chromaticity of Appendix A (u′ₙ = 0.1974, v′ₙ = 0.4640); Yₙ = 207.5 is the measured white of `XYZ_measure_RGB255.xlsx` |

---

## 5. `experiment/`

| File | Content |
|---|---|
| `color3afc_task.psyexp` | PsychoPy Builder file. The original name was `2024_10_Color3AFCタスク.psyexp` |
| `color3afc_task_lastrun.py` | Python script compiled by Builder, as run in the sessions (the local absolute path `originPath` is removed) |
| `object_position_setting.csv` | 30 rows, one per block (object × hue), giving the stimulus and option columns described in §1 |
| `alpha.xlsx` | 11 rows: the `alpha` values of one block |

---

## 6. `stimuli/`

| File | Content |
|---|---|
| `light_RGB.csv`, `dark_RGB.csv` | RGB of the control patches in PsychoPy `rgb` units (−1 … +1; 8-bit value = (v + 1) × 127.5, truncated). Row 0 is R, row 1 G, row 2 B. Columns are `<hue>_<alpha>` with `alpha` in steps of 1 from −25 to +25. Only multiples of 5 were used in the experiment |
| `code/` | Stimulus-generation scripts and `code/README.md`, which describes the colour-space pipeline |
| `images/<object>_hue+<hue>/alpha_<alpha>.png` | The 330 stimulus images (5 objects × 6 hues × 11 levels), plus the four segmented source photographs `The_{dress,shoe,plate,chair}.png`. **Not included** (see STIMULUS_PROVENANCE.md) |

---

## 7. Online studies

The data of the two online surveys (Appendix D) are described in `online/README.md`, together with their response codes.
