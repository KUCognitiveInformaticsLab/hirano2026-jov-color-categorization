"""Shows the 11 chroma-shift levels of each object x hue axis side by side.
Usage: python stimulus_viewer.py [--obje dress shoe] [--hue 250]
"""
import os
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "images")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "stimulus_viewer_output")

OBJECT_LIST = ["dress", "shoe", "plate", "chair", "control"]
HUE_LIST = [0, 70, 120, 180, 250, 300]
ALPHA_LIST = [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25]


def main():
    parser = argparse.ArgumentParser(description="Stimulus viewer")
    parser.add_argument("--obje", nargs="+", default=OBJECT_LIST)
    parser.add_argument("--hue", nargs="+", type=int, default=HUE_LIST)
    parser.add_argument("--wo-whitepoint", action="store_true",
                        help="View WO_whitepoint variants instead")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    base = os.path.join(IMAGE_DIR, "WO_whitepoint") if args.wo_whitepoint else IMAGE_DIR
    prefix = "wo_" if args.wo_whitepoint else ""

    print("=== Stimulus Viewer ===")
    print(f"  Source: {base}")
    print(f"  Objects: {args.obje}")
    print(f"  Hues: {args.hue}")
    print()

    for obje in args.obje:
        for hue in args.hue:
            fig, axes = plt.subplots(1, len(ALPHA_LIST), figsize=(20, 2))

            all_found = True
            for i, alpha in enumerate(ALPHA_LIST):
                image_path = os.path.join(base, f"{obje}_hue+{hue}", f"alpha_{alpha}.png")
                if not os.path.exists(image_path):
                    axes[i].text(0.5, 0.5, "N/A", ha="center", va="center")
                    axes[i].set_title(f"a={alpha}", fontsize=12)
                    axes[i].axis("off")
                    all_found = False
                    continue

                image = cv2.imread(image_path)
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                axes[i].imshow(image_rgb)
                axes[i].set_title(f"a={alpha}", fontsize=12)
                axes[i].axis("off")

            plt.suptitle(f"{obje} hue={hue}", fontsize=16)
            plt.tight_layout()

            fname = f"{prefix}{obje}_hue{hue}.png"
            fig.savefig(os.path.join(OUTPUT_DIR, fname), dpi=150, bbox_inches="tight")
            plt.close(fig)

            status = "OK" if all_found else "partial"
            print(f"  {obje} hue={hue}: {status}")

    print("Done.")


if __name__ == "__main__":
    main()
