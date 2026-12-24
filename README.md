# Surface color categorization across color axes and object types: data and code

Data, experiment, stimulus-generation and analysis code for

> Hirano, J., Sawayama, M., Miyoshi, K., & Nishida, S. (in press). *Individual variation and within-observer consistency in surface color categorization across color axes and object types.* Journal of Vision.

See `CITATION.cff` for the full reference.

Contents:
- trial-level data of the laboratory experiment (30 participants tested, 27 analyzed);
- response data of the two online surveys of Appendix D (400 respondents each);
- display measurements (Konica Minolta CS-160);
- the PsychoPy experiment;
- stimulus-generation code;
- analysis code for every figure, table and number of the paper.

Stimulus images derived from third-party photographs are not included (see `docs/STIMULUS_PROVENANCE.md`).

## Preregistrations and OSF

| Study | Preregistration |
|---|---|
| Laboratory experiment | https://osf.io/tsnhr/ |
| Online1 (Appendix D) | https://osf.io/h3n9e/ |
| Online2 (Appendix D) | https://osf.io/c4fa6/ |

Differences between the preregistrations and the paper, and the results of registered tests that the paper does not report, are listed in `docs/PREREGISTRATION_DEVIATIONS.md`.

A copy of this repository is archived in the OSF project https://osf.io/b4mqv/.

## Quick start

```bash
conda env create -f environment.yml
conda activate color3afc
bash run_all.sh python
```

- `run_all.sh` runs every analysis in dependency order. It takes about one hour on a laptop.
- Console output goes to `logs/`.
- Tables and reports are written to `analysis/main/output/`, `analysis/main/additional/output/` and `online/*/analysis/output/`. Figures go to the same folders (online studies: `online/*/figures/output/`).
- The tables and reports are included in the repository, so a re-run can be checked against them:
  ```bash
  python tools/compare_outputs.py <new_output_dir> <reference_output_dir>
  ```
- Scripts that need the stimulus images are skipped if `stimuli/images/` is absent. No statistic depends on the images.

## The experiment in brief

**Images.**
- Observers saw images of four real objects (Dress, Shoe, plate, chair) and a control (two uniform patches).
- The colors of each image were redistributed along one of six hue axes in CIELUV: nominal 0°, 70°, 120°, 180°, 250° and 300°, measured 0°, 72°, 119°, 180°, 253° and 299°.
- The whole distribution was then shifted along the axis in 11 steps (chroma shift −5 … +5).

**Task.** On each trial the observer categorized a lighter and a darker target region of the image as positive color (the hue of the axis), achromatic, or negative color (the opposite hue).

**Boundaries.**
- A logistic function was fitted for each observer, object, hue axis and target. Its 50 % point is the achromatic boundary: C\*_L for the lighter target and C\*_D for the darker target.
- Both are in measured, signed C\* units along the axis.
- Their mean is the achromatic boundary midpoint C\*_mid.

## Layout

```
.
├── run_all.sh                runs every analysis in order
├── environment.yml           Python environment
├── CITATION.cff, LICENSE, LICENSE-DATA.md
├── docs/
│   ├── DATA_DICTIONARY.md    data files and columns
│   ├── PAPER_MAP.md          figure / table / number -> script -> output
│   ├── METHODS_NOTES.md      conventions used in the code (hue labels, chroma-shift units, signs, clamping, seeds)
│   ├── PREREGISTRATION_DEVIATIONS.md  differences between the preregistrations and the paper
│   └── STIMULUS_PROVENANCE.md  source photographs and how to rebuild the stimuli
├── experiment/               PsychoPy experiment and condition files
├── stimuli/
│   ├── code/                 stimulus-generation scripts
│   └── light_RGB.csv, dark_RGB.csv   RGB of the control patches
├── data/
│   ├── main/
│   │   ├── participants.csv  participant information; column "included" marks the 27 analyzed participants
│   │   ├── raw/              trial data of the 27 analyzed participants
│   │   ├── raw_excluded/     trial data of the 3 participants excluded by the color-vision screening
│   │   └── derived/          fitted boundaries (written by the analysis)
│   └── monitor_calibration/  CS-160 measurements of the display
├── analysis/main/            main-experiment analyses (config.py holds paths and constants)
│   └── additional/           measurement-noise, object-vs-control, daylight and correlation analyses
├── online/                   the two online surveys of Appendix D
└── tools/compare_outputs.py  compares two output folders
```

## Participants and data protection

- Participants of the laboratory experiment gave written informed consent. The study was approved by the Ethics Committee of the Graduate School of Informatics, Kyoto University (KUIS-EAR-2020-003).
- The data contain no names. Participants are identified by codes only: `Sub101` … in the laboratory and study codes online.
- Three laboratory participants were excluded by the color-vision screening. Their trial data are in `data/main/raw_excluded/` and are not read by the analyses. The analyzed set is defined by `included = 1` in `data/main/participants.csv`.

## Licence

- Code: MIT (`LICENSE`).
- Data, outputs and documentation: CC BY 4.0 (`LICENSE-DATA.md`).
