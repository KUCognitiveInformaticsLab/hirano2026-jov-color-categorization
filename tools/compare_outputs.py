"""Compares two output folders: CSV, TXT and JSON files byte for byte, or numerically if the bytes differ.
Usage: python tools/compare_outputs.py <new_output_dir> <reference_output_dir>
"""
import sys, os, glob, numpy as np, pandas as pd, difflib
new, ref = sys.argv[1], sys.argv[2]
res = {"same":0,"num_close":0,"diff":[],"missing":[]}
for f in sorted(glob.glob(os.path.join(ref, "**", "*"), recursive=True)):
    if os.path.isdir(f) or not f.endswith((".csv",".txt",".json")): continue
    rel = os.path.relpath(f, ref); g = os.path.join(new, rel)
    if not os.path.exists(g): res["missing"].append(rel); continue
    a, b = open(f,'rb').read(), open(g,'rb').read()
    if a == b: res["same"]+=1; continue
    if f.endswith(".csv"):
        try:
            A, B = pd.read_csv(f), pd.read_csv(g)
            if A.shape == B.shape and list(A.columns)==list(B.columns):
                num = A.select_dtypes("number").columns
                ok = np.allclose(A[num].values.astype(float), B[num].values.astype(float), rtol=1e-6, atol=1e-9, equal_nan=True)
                oth = [c for c in A.columns if c not in num]
                ok = ok and A[oth].astype(str).equals(B[oth].astype(str))
                if ok: res["num_close"]+=1; continue
        except Exception as e: pass
    d = list(difflib.unified_diff(a.decode(errors="replace").splitlines(), b.decode(errors="replace").splitlines(), lineterm="", n=0))
    res["diff"].append((rel, len(d), d[2:8]))
print("identical:", res["same"], " numerically equal:", res["num_close"])
print("missing in new:", res["missing"])
for rel, n, d in res["diff"]:
    print("DIFF", rel, n); [print("    ", x[:160]) for x in d]
