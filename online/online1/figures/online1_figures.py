"""Online1 figures of Appendix D.

    distribution_grid.pdf   Figure D.1 (Dress and Shoe panels stacked; needs pdfjam, part of TeX Live)
    crosstab_grid.pdf       Figure D.2

Inputs: ../analysis/output/ (run online1_analysis.py first) and data/responses.csv.
Bar colors follow Figure C.1 (Dress anchored at 253 deg, Shoe at 180 deg, plus the rotation).
Thumbnails of the rotated photographs are drawn only if stimuli/<object>_rot<angle>.png exist; they are not distributed.

Run:  python online1_figures.py
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO = STUDY.parents[1]
RES = STUDY / "analysis" / "output"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(STUDY / "analysis"))
sys.path.insert(0, str(REPO / "analysis" / "main"))
import online1_coding as m
import Fig_PerceptualType_Proportion as lab_types

ANCHOR = {"dress": 250, "shoe": 180}


def palette_for(obj, rotation):
    colors = lab_types.type_colors((ANCHOR[obj] + rotation) % 360)
    return dict(zip(lab_types.TYPE_ORDER, [list(map(float, c)) for c in colors]))


def short_label(s):
    return s.replace("YellowGreen","YG").replace("Emerald","Green").replace("Cyan","Turquoise")


LIGHT_ANCHORED_POS=m.LIGHT_ANCHORED_POS


def names_for(obj,angle):
    labs=m.CATEGORY_LABELS_EN[(obj,angle)]
    light_pos=LIGHT_ANCHORED_POS[obj]
    dark_pos=1-light_pos
    return [short_label(labs[light_pos]),short_label(labs[2]),short_label(labs[dark_pos])]

matplotlib.rcdefaults()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
counts=pd.read_csv(RES/'category_counts.csv')
counts=counts[(counts['subset']=='Screen-passing')&(counts.coding=='recl')]
keys=['white_chromatic','two_chromatic','chromatic_dark','other']
types=['DRC','BC','LRC','Other']
for obj in ['dress','shoe']:
 d=counts[counts.object==obj].sort_values('angle')
 assert len(d)==4 and np.all(d[keys].sum(axis=1).values==365)
 fig,ax=plt.subplots(figsize=(7.1,3.05))
 fig.subplots_adjust(left=.115,right=.99,bottom=.20,top=.60)
 source=STUDY/'stimuli'
 for i,angle in enumerate([0,90,180,270]):
  center=.115+.875*(i+.5)/4.35
  thumb=fig.add_axes([center-.09,.665,.18,.32])
  if (source/f'{obj}_rot{angle}.png').exists():
   thumb.imshow(plt.imread(source/f'{obj}_rot{angle}.png'),interpolation='lanczos')
  thumb.axis('off')
 BAR_W=.7;RIGHT_EDGE=BAR_W/2;LEAD_X=RIGHT_EDGE+.03;LABEL_X=RIGHT_EDGE+.06

 def stacked(name,pct):
  if '-' in name:
   w1,w2=name.split('-',1)
   return f'{w1}-\n{w2}\n{pct}'
  return f'{name}\n{pct}'

 for i,(_,row) in enumerate(d.iterrows()):
  palette=palette_for(obj,int(row.angle))
  angle_names=names_for(obj,int(row.angle))+['Other']
  bottom=0;segments=[]
  for key,kind,name in zip(keys,types,angle_names):
   v=row[key]/365
   other=kind=='Other'
   ax.bar(i,v,bottom=bottom,width=BAR_W,color='white' if other else palette[kind],alpha=.92,
          edgecolor='#555' if other else 'none',linewidth=.6 if other else 0,hatch='////' if other else None)
   segments.append((name,v,bottom,bottom+v/2,'#555' if other else palette[kind]))
   bottom+=v
  assert abs(bottom-1)<1e-10
  small=[s for s in segments if 0<s[1]<.11]
  big=[s for s in segments if s[1]>=.11]
  for name,v,seg_bottom,center,color in big:
   ax.text(i,center,f'{name}\n{100*v:.1f}%',ha='center',va='center',fontsize=7.6,linespacing=1.35)
  lower=sorted([s for s in small if s[3]<.5],key=lambda s:s[3])
  upper=sorted([s for s in small if s[3]>=.5],key=lambda s:s[3],reverse=True)
  for group,y0,dy in [(lower,.11,.30),(upper,.89,-.30)]:
   for k,(name,v,seg_bottom,center,color) in enumerate(group):
    label_y=min(max(y0+k*dy,.11),.89)
    ax.plot([i+LEAD_X,i+LABEL_X-.01],[center,label_y],color='#999',lw=.55,clip_on=False,solid_capstyle='round')
    ax.text(i+LABEL_X,label_y,stacked(name,f'{100*v:.1f}%'),ha='left',va='center',
            fontsize=6.4,linespacing=1.1,color=color,clip_on=False)
 ax.set_xlim(-.5,3.85);ax.set_ylim(0,1)
 ax.set_xticks(range(4));ax.set_xticklabels(['0°','90°','180°','270°'])
 ax.set_xlabel('Hue rotation relative to Original')
 ax.set_ylabel('Proportion');ax.set_yticks([0,.5,1]);ax.set_yticklabels(['0','.5','1'])
 ax.set_axisbelow(True);ax.grid(axis='y',alpha=.4)
 fig.text(.012,.40,obj.title(),fontsize=13,fontweight='bold',ha='center',va='center',rotation=90)
 fig.savefig(OUT/f'distribution_{obj}.pdf',dpi=400);plt.close(fig)

PAGE_W, GAP_PT = 511.2, 2.0
subprocess.run(["pdfjam", "--nup", "1x2", "--papersize", f"{{{PAGE_W}pt,{219.6 * 2 + GAP_PT}pt}}",
                "--noautoscale", "true", "--scale", "1.0", "--delta", f"0 {GAP_PT}pt",
                "--outfile", str(OUT / "distribution_grid.pdf"),
                str(OUT / "distribution_dress.pdf"), str(OUT / "distribution_shoe.pdf")], check=True)
(OUT / "distribution_dress.pdf").unlink()
(OUT / "distribution_shoe.pdf").unlink()


matplotlib.rcdefaults()
CORR = pd.read_csv(RES / "correlations.csv")
CORR = CORR[CORR.subset == "Screen-passing"].set_index(["object", "angle"])

d = m.add_derived_columns(pd.read_csv(STUDY / 'data' / 'responses.csv'))
d = d[d.color_vision_label == 'normal']
TAG = 'recl'
DISPLAY_ORDER_IDX = [0, 2, 1]


def ordered_labels(obj, rot):
    labs = m.CATEGORY_LABELS_EN[(obj, rot)]
    return [short_label(labs[i]) for i in DISPLAY_ORDER_IDX]


def label(obj, rot, pos):
    return "Other" if pos == -1 else short_label(m.CATEGORY_LABELS_EN[(obj, rot)][pos])


def crosstab_for(obj, angle):
    col0 = f"{obj}_rot0_pos_{TAG}"
    colA = f"{obj}_rot{angle}_pos_{TAG}"
    labels0 = ordered_labels(obj, 0)
    labelsA = ordered_labels(obj, angle)
    row_series = d[colA].map(lambda p: label(obj, angle, p))
    col_series = d[col0].map(lambda p: label(obj, 0, p))
    idx_row = pd.Categorical(row_series, categories=labelsA, ordered=True)
    idx_col = pd.Categorical(col_series, categories=labels0, ordered=True)
    ct = pd.crosstab(idx_row, idx_col, dropna=False)
    return ct, labels0, labelsA


fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.9))
ANGLES_X = [90, 180, 270]
OBJS = ["dress", "shoe"]

for r, obj in enumerate(OBJS):
    for c, angle in enumerate(ANGLES_X):
        ax = axes[r, c]
        ct, col_labels, row_labels = crosstab_for(obj, angle)
        total_n = ct.values.sum()
        gamma = 0.4 if obj == "shoe" else 1.0
        norm = matplotlib.colors.PowerNorm(gamma=gamma, vmin=0, vmax=ct.values.max())
        ax.imshow(ct.values, cmap="Blues", norm=norm, aspect="equal")
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=25, ha="right", fontsize=8.3)
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8.3)
        for i in range(len(row_labels)):
            for j in range(len(col_labels)):
                cnt = ct.values[i, j]
                txt_color = "white" if norm(cnt) > 0.6 else "black"
                ax.text(j, i, f"{cnt}", ha="center", va="center",
                        fontsize=11.5, color=txt_color)
        n_rows, n_cols = len(row_labels), len(col_labels)
        ax.set_xticks(np.arange(-.5, n_cols), minor=True)
        ax.set_yticks(np.arange(-.5, n_rows), minor=True)
        ax.grid(which="minor", color="black", linewidth=0.6)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        row = CORR.loc[(obj, angle)]
        assert total_n == row.n_reclassified, (obj, angle, total_n, row.n_reclassified)
        if row.invalid_bootstrap > 0:
            rho_txt = f"$\\rho$ = {row.rho_reclassified:.3f}$^{{\\dagger}}$"
        else:
            rho_txt = f"$\\rho$ = {row.rho_reclassified:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]"
        ax.set_title(f"0° vs {angle}° (N={total_n})\n{rho_txt}", fontsize=9.5, pad=4, linespacing=1.3)

fig.text(0.012, 0.72, "Dress", fontsize=13, fontweight="bold", ha="center", va="center", rotation=90)
fig.text(0.012, 0.27, "Shoe", fontsize=13, fontweight="bold", ha="center", va="center", rotation=90)
fig.subplots_adjust(left=0.15, right=0.97, top=0.91, bottom=0.12, wspace=0.75, hspace=0.62)
out_path = OUT / "crosstab_grid.pdf"
fig.savefig(out_path)
print("wrote", out_path)