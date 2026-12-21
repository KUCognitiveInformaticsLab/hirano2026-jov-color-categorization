"""Generates the real-object stimuli (Dress, Shoe, plate, chair) for 6 hue axes x 11 chroma shifts.

1. Convert the object pixels of the segmented photograph (stimuli/images/The_<object>.png) to CIE L*u*v*.
2. Project u*v* on the first principal component and rotate it onto the hue axis.
3. Scale so that the lighter target lies 15 C* from the midpoint of the two targets.
4. Shift all pixels along the hue axis by alpha (-25 ... +25 in steps of 5) and save as PNG.
Target positions: experiment/object_position_setting.csv.
Usage: python generate_object_stimuli.py [--source-dir DIR] [--out-dir DIR] [--dry-run]
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from sklearn.decomposition import PCA
import colour

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STIM_DIR = os.path.dirname(SCRIPT_DIR)
REPO_DIR = os.path.dirname(STIM_DIR)
IMAGE_DIR = os.path.join(STIM_DIR, "images")
EXPERIMENT_DIR = os.path.join(REPO_DIR, "experiment")

OBJECT_LIST = ["dress", "shoe", "plate", "chair"]
HUE_LIST = [0, 70, 120, 180, 250, 300]
ALPHA_LIST = [-25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25]
TARGET_STD = 15


def Luv2RGB(Luv):
    XYZ = colour.Luv_to_XYZ(Luv)
    sRGB = colour.XYZ_to_sRGB(XYZ)
    return np.clip(sRGB * 255, 0, 255).astype("uint8")


def RGB2Luv(RGB):
    sRGB = RGB.astype("float") / 255
    XYZ = colour.sRGB_to_XYZ(sRGB)
    return colour.XYZ_to_Luv(XYZ)


def image_to_1color_axis(image_rgb, hue_theta, uv_std):
    original = image_rgb.copy()
    fitted_image = image_rgb.copy()

    flat_rgb = image_rgb.reshape([-1, 3])
    sampled = np.array(flat_rgb)
    sampled = sampled[np.sum(sampled, axis=1) != 255 * 3]
    sampled = sampled[np.sum(sampled, axis=1) != 0]

    Luv = RGB2Luv(sampled)
    L = Luv[:, :1]
    uv = Luv[:, 1:]

    pca = PCA(n_components=1)
    PC_1 = pca.fit_transform(uv)

    PC_1_scaled = (PC_1[:, 0] - PC_1[:, 0].mean()) / PC_1[:, 0].std()
    PC_1_scaled = PC_1_scaled * uv_std

    L_normalized = (L[:, 0] - L[:, 0].mean()) / L[:, 0].std()
    corr_L_PC1 = np.sum(L_normalized * PC_1_scaled)
    if corr_L_PC1 >= 0:
        uv_rotate = PC_1_scaled[:, np.newaxis] * np.array([np.cos(hue_theta), np.sin(hue_theta)])
    else:
        uv_rotate = -PC_1_scaled[:, np.newaxis] * np.array([np.cos(hue_theta), np.sin(hue_theta)])

    Luv[:, :1] = L
    Luv[:, 1:] = uv_rotate
    rgb_rotate = Luv2RGB(Luv)

    fitted_flat = np.array(fitted_image.reshape([-1, 3]))
    mask = (np.sum(fitted_flat, axis=1) != 0) & (np.sum(fitted_flat, axis=1) != 255 * 3)
    fitted_flat[mask] = rgb_rotate
    fitted_image = fitted_flat.reshape(original.shape)

    return fitted_image


def mean_luv_calc(image_rgb, width, height, x1, y1, r1):
    size_ratio = image_rgb.shape[0] / height

    patch_x = round((width / 2 + x1) * size_ratio)
    patch_y = round((height / 2 - y1) * size_ratio)
    patch_r = r1 * size_ratio / 2

    map_x, map_y = np.meshgrid(np.arange(image_rgb.shape[1]), np.arange(image_rgb.shape[0]))
    map_x = map_x - patch_x
    map_y = map_y - patch_y
    map_r = map_x ** 2 + map_y ** 2
    mask_r = (map_r <= patch_r ** 2) * 1

    masked = image_rgb * mask_r[:, :, np.newaxis]
    flat = masked.reshape([-1, 3])
    filtered = flat[np.sum(flat, axis=1) != 0]

    Luv = RGB2Luv(filtered)
    return Luv.mean(axis=0)


def calc_PCA(image_rgb):
    flat = image_rgb.reshape([-1, 3])
    sampled = np.array(flat)
    sampled = sampled[np.sum(sampled, axis=1) != 255 * 3]
    sampled = sampled[np.sum(sampled, axis=1) != 0]

    sRGB = sampled.astype("float") / 255
    XYZ = colour.sRGB_to_XYZ(sRGB)
    Luv = colour.XYZ_to_Luv(XYZ)

    uv = Luv[:, 1:]
    pca = PCA(n_components=1)
    PC1 = pca.fit_transform(uv)[:, 0]
    L = Luv[:, 0]

    return PC1, pca.components_, L


def white_point_shift(image_rgb, hue, target_std, alpha_list,
                      width, height, x1, y1, x2, y2, r1, r2,
                      save_path=None, obje_name=None):
    radian = hue / 180 * np.pi
    converted_img = image_to_1color_axis(image_rgb, radian, target_std)

    sRGB_01 = converted_img.astype("float") / 255
    XYZ = colour.sRGB_to_XYZ(sRGB_01)
    Luv = colour.XYZ_to_Luv(XYZ)

    mean_Luv_1 = mean_luv_calc(converted_img, width, height, x1, y1, r1)
    mean_Luv_2 = mean_luv_calc(converted_img, width, height, x2, y2, r2)
    mean_Luv_mid = (mean_Luv_1 + mean_Luv_2) / 2

    Luv -= [0, mean_Luv_mid[1], mean_Luv_mid[2]]
    mean_Luv_1 -= [0, mean_Luv_mid[1], mean_Luv_mid[2]]
    before_uv_strength = (mean_Luv_1[1] ** 2 + mean_Luv_1[2] ** 2) ** 0.5

    Luv *= [1, target_std / before_uv_strength, target_std / before_uv_strength]

    PC1, pc1_components, L = calc_PCA(converted_img)

    corr_L_PC1 = np.sum(L * PC1)
    if corr_L_PC1 < 0:
        pc1_components = -1 * pc1_components

    for a in alpha_list:
        Luv_shifted = Luv + np.array([0, pc1_components[0, 0] * a, pc1_components[0, 1] * a])

        XYZ_shifted = colour.Luv_to_XYZ(Luv_shifted)
        rgb_shifted_01 = colour.XYZ_to_sRGB(XYZ_shifted)
        rgb_shifted_255 = np.clip(rgb_shifted_01 * 255, 0, 255).astype("uint8")
        bgr_shifted = rgb_shifted_255[:, :, [2, 1, 0]]

        if save_path is not None:
            out_dir = os.path.join(save_path, f"{obje_name}_hue+{hue}")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"alpha_{a}.png")
            cv2.imwrite(out_path, bgr_shifted)


def main():
    parser = argparse.ArgumentParser(description="Generate object stimuli")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print parameters without writing files")
    parser.add_argument("--source-dir", default=IMAGE_DIR,
                        help="folder holding The_<object>.png (default: stimuli/images)")
    parser.add_argument("--out-dir", default=IMAGE_DIR,
                        help="where <object>_hue+<hue>/ folders are written (default: stimuli/images)")
    args = parser.parse_args()

    position_csv = os.path.join(EXPERIMENT_DIR, "object_position_setting.csv")
    data_df = pd.read_csv(position_csv)

    print("=== Object Stimulus Generation ===")
    print(f"  Objects:    {OBJECT_LIST}")
    print(f"  Hues:       {HUE_LIST}")
    print(f"  Alpha:      {ALPHA_LIST}")
    print(f"  target_std: {TARGET_STD}")
    print(f"  colour-science version: {colour.__version__}")
    print()

    for obje in OBJECT_LIST:
        image_path = os.path.join(args.source_dir, f"The_{obje}.png")
        image = cv2.imread(image_path)
        image_rgb = image[:, :, [2, 1, 0]]

        for hue in HUE_LIST:
            df = data_df[data_df["obje"] == obje]
            width = df.iloc[0]["width"]
            height = df.iloc[0]["height"]
            x1, y1 = df.iloc[0]["x_L"], df.iloc[0]["y_L"]
            x2, y2 = df.iloc[0]["x_D"], df.iloc[0]["y_D"]
            r1, r2 = df.iloc[0]["r_L"], df.iloc[0]["r_D"]

            if args.dry_run:
                print(f"  Would generate: {obje}_hue+{hue}/ (11 images)")
            else:
                white_point_shift(
                    image_rgb, hue, TARGET_STD, ALPHA_LIST,
                    width, height, x1, y1, x2, y2, r1, r2,
                    save_path=args.out_dir, obje_name=obje,
                )
                print(f"  Generated: {obje}_hue+{hue}/")

    print("Done.")


if __name__ == "__main__":
    main()
