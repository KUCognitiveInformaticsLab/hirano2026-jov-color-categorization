# Stimulus provenance

## Source photographs

The stimuli of the four real-object conditions were generated from four photographs with the background removed (`The_<object>.png`, object on black).

| Object | Source |
|---|---|
| Dress | The #TheDress photograph (2015) |
| Shoe | The #TheShoe photograph (2017) |
| plate | Shutterstock, image ID 2414628747 |
| chair | Shutterstock, image ID 1037228875 |

These photographs are owned by third parties. This repository does not include them, the 264 object stimuli derived from them, or figures that show them.

The 66 control stimuli (two uniform patches on black) are generated entirely by code from `stimuli/light_RGB.csv` and `stimuli/dark_RGB.csv`:

```bash
python stimuli/code/generate_control_stimuli.py
```

## Rebuilding the object stimuli

1. Obtain the four photographs from their sources.
2. Remove the background so that every non-object pixel is black (0, 0, 0).
3. Save the results as `stimuli/images/The_dress.png`, `The_shoe.png`, `The_plate.png` and `The_chair.png`. The target positions in `experiment/object_position_setting.csv` are relative to the image, so the crop determines where the targets fall.
4. Run:
   ```bash
   python stimuli/code/generate_object_stimuli.py
   ```

The resulting images match the experimental images only as closely as the segmentation matches the original one. The analyses do not use the images: boundaries are expressed in the measured chroma of the control patches (`docs/METHODS_NOTES.md` §2).
