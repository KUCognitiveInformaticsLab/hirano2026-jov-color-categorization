"""Results: Shoe 180 deg boundary midpoints by the reported color of the original shoe photograph.
Output: output/report_shoe_original_groups.txt
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from config import HUE_LIST, OBJE_LIST, SUB_LIST
import paper_numbers as m

M = m.csp_matrix()
sf = pd.read_csv(os.path.join(m.DATA_DIR, "..", "participants.csv"))
sf = sf[sf.SubID.isin(SUB_LIST)].set_index("SubID").loc[SUB_LIST]
v = M[:, OBJE_LIST.index("shoe"), HUE_LIST.index(180)]
wp = v[(sf.shoe_type == "WP").values]
tg = v[(sf.shoe_type == "TG").values]
L = [
    "Shoe, 180 deg axis: achromatic boundary midpoints (C* units)",
    f"pink-white  n={len(wp)}  values={np.round(wp, 2).tolist()}",
    f"gray-turq.  n={len(tg)}  mean={tg.mean():.2f}  SD={tg.std(ddof=1):.2f}  "
    f"median={np.median(tg):.2f}  range=[{tg.min():.2f}, {tg.max():.2f}]",
    f"gray-turquoise observers above the lower pink-white value: {(tg > wp.min()).sum()}",
    f"gray-turquoise observers at/above the higher pink-white value: {(tg >= wp.max() - 1e-9).sum()}",
]
print("\n".join(L))
open(os.path.join(HERE, "output", "report_shoe_original_groups.txt"), "w").write("\n".join(L) + "\n")
