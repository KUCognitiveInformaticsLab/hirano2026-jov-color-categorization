# Experiment (PsychoPy v2021.2.3)

| File | Purpose |
|---|---|
| `color3afc_task.psyexp` | Builder file |
| `color3afc_task_lastrun.py` | Script compiled by Builder, as run in the sessions |
| `object_position_setting.csv` | One row per block (object × hue). The outer loop runs once over these rows in random order |
| `alpha.xlsx` | The 11 chroma-shift levels (`alpha`) of a block. The inner loop runs 3 repetitions in random order |

## Running it

1. Install PsychoPy 2021.2.3. Later versions may need the Builder file to be recompiled.
2. Make the stimulus images reachable as `experiment/stimulus/`, because the script loads `./stimulus/<object>_hue+<hue>/alpha_<alpha>.png`. For example:
   ```bash
   cd experiment && ln -s ../stimuli/images stimulus
   ```
3. Run:
   ```bash
   python color3afc_task_lastrun.py
   ```
   or open the `.psyexp` file in Builder. Enter the participant code in the start dialog.
4. Data are written to `experiment/data/<participant>_2024_10_Color3AFCタスク_<date>.csv`, together with `.log` and `.psydat` files. "タスク" means "task".

## Display and responses

**Window.**
- Full screen, units = `height`, colour space `rgb`.
- The original setup was an EIZO ColorEdge CS2740 in native-gamut mode, in a lit room (1077 lx, 4840 K), with a light-shielding hood. See the paper's Apparatus section.

**Screen sequence.**
- Each block starts with an instruction screen (space) and a screen showing the target positions (space).
- In each trial:
  1. The image appears, centred at (0, 0.1).
  2. After 0.5 s, the target markers appear: a single circle for the lighter target and a double circle for the darker target.
  3. The response options appear below the image.

**Response keys.**

| Target | Left = positive color | Middle = achromatic | Right = negative color |
|---|---|---|---|
| Lighter target | `q` | `w` | `e` |
| Darker target | `j` | `k` | `l` |

- The space bar confirms both answers and ends the trial.
- The answers are stored as `Answer_light` / `Answer_dark` = −1 / 0 / +1 (left / middle / right). See `docs/DATA_DICTIONARY.md`.
