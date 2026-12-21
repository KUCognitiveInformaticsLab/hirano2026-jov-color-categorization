"""Online1: coding of the responses (imported by online1_analysis.py and the figure script).

- CATEGORY_LABELS_EN: the three color-pair options of each image, in presentation order; "Other" was the fourth.
  Index 2 is the opposing-chromatic pair; index LIGHT_ANCHORED_POS[object] is the darker-region-chromatic pair
  (the pair that names the lighter region white); the remaining index is the lighter-region-chromatic pair.
- RECLASSIFY_MAP: free-text "Other" answers coded as one of the three options, keyed by (object, rotation, text).
- Color-vision screen: one image with three plates (24, 73, 51); a respondent passes when all three are read.
  ISHIHARA_OVERRIDES gives the scoring of answers that are not six digits; ISHIHARA_INVALID_RESPONSE_PIDS lists
  answers that copied the example text. Respondents who do not pass form the excluded group (35 of 400).
- add_derived_columns(df) adds, for each image, the option index before (_pos_raw) and after (_pos_recl) coding
  the free text (-1 = Other), the per-rotation retention flags and the screening result (color_vision_label).
"""
import re
import unicodedata
import numpy as np
import pandas as pd
from scipy import stats

ANGLES = [90, 180, 270]
TRIALS = [("dress", 0), ("shoe", 0), ("dress", 90), ("shoe", 90),
          ("dress", 180), ("shoe", 180), ("dress", 270), ("shoe", 270)]

CATEGORY_LABELS_EN = {
    ("dress", 0):   ["White-Gold", "Blue-Black", "Blue-Gold"],
    ("dress", 90):  ["White-Green", "Pink-Black", "Pink-Green"],
    ("dress", 180): ["White-Blue", "Yellow-Black", "Yellow-Blue"],
    ("dress", 270): ["White-Pink", "Emerald-Black", "Emerald-Pink"],
    ("shoe", 0):    ["Cyan-Gray", "White-Pink", "Cyan-Pink"],
    ("shoe", 90):   ["Purple-Gray", "White-YellowGreen", "Purple-YellowGreen"],
    ("shoe", 180):  ["Pink-Gray", "White-Cyan", "Pink-Cyan"],
    ("shoe", 270):  ["YellowGreen-Gray", "White-Purple", "YellowGreen-Purple"],
}
LIGHT_ANCHORED_POS = {"dress": 0, "shoe": 1}

RECLASSIFY_MAP = {
    ("dress", 90, "ピンクと深緑色"): 2, ("dress", 90, "ピンクとグリーン"): 2,
    ("dress", 180, "黄色と紺"): 2,
    ("shoe", 0, "ターコイズブルーとグレー"): 0,
    ("shoe", 90, "薄紫とグレー"): 0,
    ("shoe", 180, "グレーにピンク"): 0,
    ("dress", 90, "黒と紫"): 1, ("dress", 90, "ピンクとグレー"): 1, ("dress", 90, "赤紫と黒"): 1,
    ("dress", 180, "黄色とグレー"): 1, ("dress", 180, "黄色と濃い灰色"): 1,
    ("dress", 270, "エメラルドグリーンと紫"): 2, ("dress", 270, "エメラルドグリーンとパープル"): 2,
    ("dress", 270, "エメラルドグリーンと紫色"): 2, ("dress", 270, "エメラルドグリーンとバイオレット"): 2,
    ("dress", 270, "緑と紫"): 2, ("dress", 270, "エメラルドグリーンとくすんだ紫"): 2,
    ("dress", 270, "エメラルドグリーンとムラサキ"): 2, ("dress", 270, "エメラルドグリーンとダークグレイ"): 1,
    ("shoe", 0, "グリーンとグレー"): 0, ("shoe", 0, "灰色と薄い緑"): 0,
    ("shoe", 0, "ミントグリーンとグレー"): 0, ("shoe", 0, "エメラルドグリーンとグレー"): 0,
    ("shoe", 0, "薄緑とグレー"): 0, ("shoe", 0, "緑色とグレー"): 0,
    ("shoe", 0, "ライトグリーンとグレー"): 0, ("shoe", 0, "グレーとグリーン"): 0,
    ("shoe", 0, "グレーにエメランドグリーン"): 0, ("shoe", 0, "薄いグリーンとグレー"): 0,
    ("shoe", 0, "緑とグレー"): 0, ("shoe", 0, "薄い緑色とグレ−"): 0,
    ("shoe", 0, "グレーとミントグリーン"): 0, ("shoe", 0, "グレーとペパーミントグリーン"): 0,
    ("shoe", 0, "グレーとうぐいす色"): 0, ("shoe", 0, "グレーとウグイス色"): 0,
    ("shoe", 0, "ペパーミントグリーンとグレー"): 0, ("shoe", 0, "青緑とグレー"): 0,
    ("shoe", 90, "ピンクとグレー"): 0, ("shoe", 90, "薄ピンクとグレー"): 0,
    ("shoe", 90, "グレーとピンク"): 0, ("shoe", 90, "グレーと薄いピンク"): 0,
    ("shoe", 90, "ピンクとグレーとグレー"): 0,
    ("shoe", 270, "白とピンク"): 1,
    ("dress", 180, "青と金"): 2, ("dress", 180, "金と青"): 2, ("dress", 180, "金色と紺色"): 2,
    ("dress", 180, "金にネイビー"): 2, ("dress", 180, "茶色と青"): 2, ("dress", 180, "金色と青"): 2,
    ("dress", 180, "ゴールドと青"): 2,
    ("shoe", 90, "ピンクとベージュ"): 2, ("shoe", 90, "白とベージュ"): 1, ("shoe", 90, "ピンクと薄茶色"): 2,
    ("dress", 270, "エメラルドグリーンと赤茶色"): 2, ("dress", 270, "緑色と茶色"): 2,
    ("dress", 270, "デイトナグリーンと艦底色"): 2, ("dress", 270, "緑色と小豆色"): 2,
    ("dress", 270, "エメラルドグリーンと紫がかった茶"): 2,
}

ISHIHARA_TARGETS = {"deutan": "24", "protan": "73", "tritan": "51"}
ISHIHARA_OVERRIDES = {
    336: (False, False, True), 84: (False, True, True), 122: (True, True, False),
    151: (True, True, False), 343: (True, True, False), 136: (True, False, True),
    342: (True, False, True), 146: (True, False, True), 290: (True, True, False),
    171: (True, True, True), 71: (True, False, False),
}
ISHIHARA_INVALID_RESPONSE_PIDS = {309}


def clean_digits(s):
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    return re.sub(r"\D", "", s)


def score_ishihara(df):
    labels, n_correct = [], []
    for pid, raw in zip(df["participant_id"], df["ishihara_raw_response"]):
        if pid in ISHIHARA_INVALID_RESPONSE_PIDS:
            labels.append("invalid_response")
            n_correct.append(np.nan)
            continue
        if pid in ISHIHARA_OVERRIDES:
            d, p, t = ISHIHARA_OVERRIDES[pid]
        else:
            digits = clean_digits(raw)
            if len(digits) != 6:
                raise ValueError(f"participant {pid}: unexpected digit length in '{raw}'")
            d = digits[0:2] == ISHIHARA_TARGETS["deutan"]
            p = digits[2:4] == ISHIHARA_TARGETS["protan"]
            t = digits[4:6] == ISHIHARA_TARGETS["tritan"]
        nc = int(d) + int(p) + int(t)
        n_correct.append(nc)
        labels.append("normal" if nc == 3 else "atypical")
    df = df.copy()
    df["color_vision_label"] = labels
    df["ishihara_n_correct"] = n_correct
    return df


def parse_response_to_pos(obj, rot, response_text):
    if response_text == "Other":
        return -1
    return CATEGORY_LABELS_EN[(obj, rot)].index(response_text)


def add_derived_columns(df):
    df = df.copy()
    for obj, rot in TRIALS:
        resp_col = f"{obj}_rot{rot}_response"
        other_col = f"{obj}_rot{rot}_other_text_ja"
        pos_raw, pos_recl = [], []
        for resp, other in zip(df[resp_col], df[other_col]):
            p = parse_response_to_pos(obj, rot, resp)
            pos_raw.append(p)
            if p == -1:
                key = (obj, rot, other if isinstance(other, str) else "")
                if key in RECLASSIFY_MAP:
                    pos_recl.append(RECLASSIFY_MAP[key])
                else:
                    pos_recl.append(-1)
            else:
                pos_recl.append(p)
        df[f"{obj}_rot{rot}_pos_raw"] = pos_raw
        df[f"{obj}_rot{rot}_pos_recl"] = pos_recl

    for tag in ["raw", "recl"]:
        for obj in ["dress", "shoe"]:
            base = df[f"{obj}_rot0_pos_{tag}"]
            for angle in ANGLES:
                cur = df[f"{obj}_rot{angle}_pos_{tag}"]
                df[f"retained_{obj}_{angle}_{tag}"] = (cur == base).astype(int)
            df[f"retention_{obj}_{tag}"] = df[[f"retained_{obj}_{a}_{tag}" for a in ANGLES]].mean(axis=1)
        df[f"dress_light_anchored_baseline_{tag}"] = (df[f"dress_rot0_pos_{tag}"] == LIGHT_ANCHORED_POS["dress"]).astype(int)
        df[f"shoe_light_anchored_baseline_{tag}"] = (df[f"shoe_rot0_pos_{tag}"] == LIGHT_ANCHORED_POS["shoe"]).astype(int)

    df = score_ishihara(df)
    return df
