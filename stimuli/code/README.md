# Stimulus Generation — Colour Space Parameters

This document describes all parameters involved in the sRGB ↔ CIE L\*u\*v\* colour space conversions used for stimulus generation. The conversions are performed by the `colour-science` Python library (v0.4.1).

## 1. Overview of the Conversion Pipeline

```
Original photo (sRGB, 8-bit)
  → [sRGB EOTF decoding]  → linear RGB
  → [3×3 matrix]          → CIE XYZ (D65)
  → [CIE 1976 formulas]   → CIE L*u*v*
  ← [inverse formulas]    ← (manipulation in L*u*v*)
  → CIE XYZ → linear RGB → [sRGB OETF encoding] → sRGB → clip [0, 255]
```

## 2. sRGB Colour Space (IEC 61966-2-1)

### 2.1 Chromaticity Primaries

| Primary | x      | y      |
|---------|--------|--------|
| Red     | 0.6400 | 0.3300 |
| Green   | 0.3000 | 0.6000 |
| Blue    | 0.1500 | 0.0600 |

### 2.2 Reference White Point: CIE Standard Illuminant D65

| Parameter         | Value           |
|-------------------|-----------------|
| Chromaticity (x)  | 0.3127          |
| Chromaticity (y)  | 0.3290          |
| X_n (Y_n = 1)     | 0.95045593      |
| Y_n               | 1.00000000      |
| Z_n               | 1.08905775      |

### 2.3 sRGB Transfer Function (EOTF / "Gamma")

The sRGB standard uses a **piecewise** transfer function (not a simple gamma of 2.2):

**Decoding (sRGB → linear):**

```
If V ≤ 0.04045:   L = V / 12.92
If V > 0.04045:   L = ((V + 0.055) / 1.055)^2.4
```

**Encoding (linear → sRGB):**

```
If L ≤ 0.0031308:  V = 12.92 × L
If L > 0.0031308:  V = 1.055 × L^(1/2.4) − 0.055
```

where V is the sRGB value [0, 1] and L is the linear-light value [0, 1].

### 2.4 Chromatic Adaptation Transform

The `colour-science` library uses **CAT02** as the default chromatic adaptation transform for `sRGB_to_XYZ()` and `XYZ_to_sRGB()`. Since both the sRGB whitepoint and the L\*u\*v\* illuminant are D65, this transform acts as an identity (no chromatic adaptation is applied).

## 3. CIE 1976 L\*u\*v\* Colour Space

### 3.1 Forward Transform: XYZ → L\*u\*v\*

Given tristimulus values (X, Y, Z) and reference white (X_n, Y_n, Z_n):

**Lightness L\*:**

```
If Y/Y_n > (6/29)^3 ≈ 0.008856:
    L* = 116 × (Y/Y_n)^(1/3) − 16

Otherwise:
    L* = (29/3)^3 × (Y/Y_n) = 903.3 × (Y/Y_n)
```

**Chromaticity coordinates u', v':**

```
u' = 4X / (X + 15Y + 3Z)
v' = 9Y / (X + 15Y + 3Z)
```

**Chromatic channels u\*, v\*:**

```
u* = 13 × L* × (u' − u'_n)
v* = 13 × L* × (v' − v'_n)
```

### 3.2 Reference White Point in u'v'

For D65 (x = 0.3127, y = 0.3290):

| Parameter | Value              |
|-----------|--------------------|
| u'_n      | 0.19783000664283   |
| v'_n      | 0.46831999493879   |

### 3.3 Inverse Transform: L\*u\*v\* → XYZ

```
u' = u* / (13 × L*) + u'_n
v' = v* / (13 × L*) + v'_n

If L* > 8:
    Y = Y_n × ((L* + 16) / 116)^3
Otherwise:
    Y = Y_n × L* × (3/29)^3

X = Y × (9u') / (4v')
Z = Y × (12 − 3u' − 20v') / (4v')
```

## 4. Stimulus Manipulation Parameters

### 4.1 Object Stimuli (`generate_object_stimuli.py`)

| Parameter    | Value  | Description                                        |
|--------------|--------|----------------------------------------------------|
| target_std   | 15     | Target SD of u\*v\* projection (in L\*u\*v\* units) |
| alpha range  | [−25, +25] | Chroma shift along PCA axis (step = 5)         |
| Hue angles   | 0°, 70°, 120°, 180°, 250°, 300° | Projection angles in u\*v\* plane |

**Procedure for each object × hue:**

1. **PCA projection**: Extract non-background pixels, convert to L\*u\*v\*, apply PCA to the u\*-v\* plane to find the principal colour axis.
2. **Hue rotation**: Project all u\*v\* values onto a 1-D axis at the specified hue angle θ: `u* = score × cos(θ)`, `v* = score × sin(θ)`. The sign is chosen so that the PCA score correlates positively with L\* (i.e., lighter regions project to higher chroma values).
3. **White-point centring**: Compute mean L\*u\*v\* at two diagnostic patches (lighter target and darker target). Shift all pixels so the midpoint of the two patches sits at u\* = v\* = 0.
4. **Rescaling**: Scale u\* and v\* so that the distance from origin to the lighter-target mean equals `target_std = 15`.
5. **Chroma shifting**: For each alpha value α, shift all pixels by `α × PC1_direction` in the u\*v\* plane.
6. **Gamut clipping**: Convert back to sRGB and clip to [0, 255].

### 4.2 Diagnostic Patch Positions (`object_position_setting.csv`)

Patch locations are specified in normalised stimulus coordinates (origin at image centre):

| Object  | width | height | x_L   | y_L   | r_L  | x_D   | y_D   | r_D  |
|---------|-------|--------|-------|-------|------|-------|-------|------|
| dress   | 0.49  | 0.75   | −0.07 | 0.19  | 0.05 | −0.02 | 0.05  | 0.05 |
| shoe    | 0.79  | 0.75   | 0.10  | −0.04 | 0.05 | 0.14  | −0.25 | 0.05 |
| plate   | 0.83  | 0.75   | −0.10 | −0.05 | 0.05 | 0.10  | −0.05 | 0.05 |
| chair   | 0.76  | 0.75   | 0.27  | −0.10 | 0.05 | 0.10  | 0.18  | 0.05 |
| control | 0.80  | 0.80   | −0.10 | 0.00  | 0.05 | 0.10  | 0.00  | 0.05 |

- `(x_L, y_L, r_L)` = lighter target patch (centre x, centre y, radius)
- `(x_D, y_D, r_D)` = darker target patch
- All values in normalised units relative to the image dimensions

### 4.3 Control Stimuli (`generate_control_stimuli.py`)

Control stimuli consist of two uniform-colour circles (radius = 80 px) on a black background (1600 × 1600 px). The circle colours are pre-computed and stored in `light_RGB.csv` and `dark_RGB.csv`, derived from the same L\*u\*v\* manipulation pipeline applied to uniform patches rather than object images.

## 5. Software Environment

| Component          | Version / Details                              |
|--------------------|------------------------------------------------|
| Python             | 3.8                                            |
| colour-science     | 0.4.1                                          |
| OpenCV (cv2)       | Used for image I/O (BGR ↔ RGB conversion)      |
| scikit-learn       | PCA decomposition                              |
| CIE Observer       | 1931 2° Standard Observer                      |
| Illuminant         | D65 (all conversions)                          |

## 6. File Inventory

### Python Scripts

| Script                         | Purpose                                |
|--------------------------------|----------------------------------------|
| `generate_object_stimuli.py`   | Generate object stimulus images        |
| `generate_control_stimuli.py`  | Generate control stimulus images       |
| `distribution_checker.py`      | Visualise pixel colour distributions   |
| `stimulus_viewer.py`           | Quick-view stimulus image grids        |

### Data Files

| File                          | Description                                                  |
|-------------------------------|--------------------------------------------------------------|
| `../images/The_dress.png` etc. | Original object photographs (segmented, black background); not included |
| `../light_RGB.csv`            | Control lighter-patch RGB in PsychoPy units (−1 … 1)         |
| `../dark_RGB.csv`             | Control darker-patch RGB in PsychoPy units (−1 … 1)          |
| `../../experiment/object_position_setting.csv` | Target positions and response-option colours per condition |

### Generated Directories

```
stimuli/images/<obje>_hue+<hue>/alpha_<alpha>.png    (e.g., dress_hue+250/alpha_0.png)
```

Both generators take `--out-dir` to write elsewhere; `generate_object_stimuli.py` also takes `--source-dir`.

Each directory contains 11 PNG images (alpha = −25 to +25, step 5).

## 7. Notes

- The `colour-science` library's `sRGB_to_XYZ()` and `XYZ_to_Luv()` functions both default to the **D65 illuminant** (CIE 1931 2° observer, x = 0.3127, y = 0.3290). These defaults were used throughout without modification.
- The L\*u\*v\* computations follow the standard CIE 1976 formulas exactly. No non-standard parameters or approximations were introduced.
- Gamut clipping (`np.clip(sRGB, 0, 255)`) is applied after the inverse transform. Out-of-gamut pixels are clipped independently per channel.
