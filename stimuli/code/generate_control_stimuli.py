"""Generates the control stimuli: two uniform circles on black, with the RGB values in stimuli/light_RGB.csv and
stimuli/dark_RGB.csv (PsychoPy rgb units, -1 ... 1).
Usage: python generate_control_stimuli.py [--out-dir DIR] [--dry-run]
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STIM_DIR = os.path.dirname(SCRIPT_DIR)
REPO_DIR = os.path.dirname(STIM_DIR)
IMAGE_DIR = os.path.join(STIM_DIR, "images")
EXPERIMENT_DIR = os.path.join(REPO_DIR, "experiment")

HUE_LIST = [0, 70, 120, 180, 250, 300]
ALPHA_LIST = [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25]
IMAGE_SIZE = 1600
CIRCLE_RADIUS = 80


def create_control(rgb1, rgb2, radius=80, width=1600, height=1600):
    center_y = height // 2
    left_center_x = width // 2 - width // 8
    right_center_x = width // 2 + width // 8

    image = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(image)

    left_bbox = [
        (left_center_x - radius, center_y - radius),
        (left_center_x + radius, center_y + radius),
    ]
    draw.ellipse(left_bbox, fill=tuple(rgb1))

    right_bbox = [
        (right_center_x - radius, center_y - radius),
        (right_center_x + radius, center_y + radius),
    ]
    draw.ellipse(right_bbox, fill=tuple(rgb2))

    return np.array(image)


def main():
    parser = argparse.ArgumentParser(description="Generate control stimuli")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print parameters without writing files")
    parser.add_argument("--out-dir", default=IMAGE_DIR,
                        help="where control_hue+<hue>/ folders are written (default: stimuli/images)")
    args = parser.parse_args()

    light_rgb_df = pd.read_csv(os.path.join(STIM_DIR, "light_RGB.csv"), index_col=0)
    dark_rgb_df = pd.read_csv(os.path.join(STIM_DIR, "dark_RGB.csv"), index_col=0)

    print("=== Control Stimulus Generation ===")
    print(f"  Hues:        {HUE_LIST}")
    print(f"  Alpha:       {ALPHA_LIST}")
    print(f"  Image size:  {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Radius:      {CIRCLE_RADIUS} px")
    print()

    obje = "control"

    for hue in HUE_LIST:
        for alpha in ALPHA_LIST:
            col_key = f"{hue}_{alpha}"

            light_RGB = np.array(light_rgb_df[col_key])
            dark_RGB = np.array(dark_rgb_df[col_key])

            light_RGB_uint8 = ((light_RGB + 1) * 127.5).astype("uint8")
            dark_RGB_uint8 = ((dark_RGB + 1) * 127.5).astype("uint8")

            image_rgb = create_control(
                light_RGB_uint8, dark_RGB_uint8,
                CIRCLE_RADIUS, IMAGE_SIZE, IMAGE_SIZE,
            )

            if args.dry_run:
                print(f"  Would write: {obje}_hue+{hue}/alpha_{alpha}.png")
            else:
                out_dir = os.path.join(args.out_dir, f"{obje}_hue+{hue}")
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"alpha_{alpha}.png")
                cv2.imwrite(out_path, image_rgb[:, :, [2, 1, 0]])

        if not args.dry_run:
            print(f"  Generated: {obje}_hue+{hue}/")

    print("Done.")


if __name__ == "__main__":
    main()
