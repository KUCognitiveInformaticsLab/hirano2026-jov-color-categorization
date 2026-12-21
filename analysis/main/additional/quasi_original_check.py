"""Appendix B: selection of the quasi-original stimuli (smallest distance between the target midpoints of a
stimulus and of the original photograph in u*v*). Needs stimuli/images/ (not distributed).
Output: output/quasi_original_midpoint_error.csv
"""
import os, sys, importlib.util
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("qo", os.path.join(ROOT, "Fig_QuasiOriginal_ChromaticityOverlay.py"))
qo = importlib.util.module_from_spec(spec); spec.loader.exec_module(qo)

pos_df = pd.read_csv(os.path.join(qo.EXP_DIR, "object_position_setting.csv"), index_col=0)
HUES = [0, 70, 120, 180, 250, 300]
ALPHAS = list(range(-25, 30, 5))
rows = []
for obje in ["dress", "shoe"]:
    orig = qo.load_image_rgb(os.path.join(qo.STIMULUS_DIR, f"The_{obje}.png"))
    for hue in HUES:
        pr = pos_df[(pos_df["obje"] == obje) & (pos_df["hue"] == hue)].iloc[0]
        mo = (qo.mean_luv_patch(orig, pr.width, pr.height, pr.x_L, pr.y_L, pr.r_L)[1:] +
              qo.mean_luv_patch(orig, pr.width, pr.height, pr.x_D, pr.y_D, pr.r_D)[1:]) / 2
        for a in ALPHAS:
            p = os.path.join(qo.STIMULUS_DIR, f"{obje}_hue+{hue}", f"alpha_{a}.png")
            if not os.path.exists(p):
                continue
            img = qo.load_image_rgb(p)
            ms = (qo.mean_luv_patch(img, pr.width, pr.height, pr.x_L, pr.y_L, pr.r_L)[1:] +
                  qo.mean_luv_patch(img, pr.width, pr.height, pr.x_D, pr.y_D, pr.r_D)[1:]) / 2
            rows.append(dict(obje=obje, hue=hue, alpha=a, shift=a / 5, err=float(np.linalg.norm(ms - mo))))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "output", "quasi_original_midpoint_error.csv"), index=False)
for obje in ["dress", "shoe"]:
    d = df[df.obje == obje].sort_values("err")
    print(f"\n== {obje}: 5 smallest target-midpoint errors over all hue axes x chroma shifts")
    print(d.head(5).to_string(index=False))
    own = {"dress": 250, "shoe": 180}[obje]
    print(f"-- along the {own} deg axis, all shifts:")
    print(df[(df.obje == obje) & (df.hue == own)][["shift", "err"]].round(2).to_string(index=False))
