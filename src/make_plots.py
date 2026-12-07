"""
Make report figures from the summary CSVs written by src/fiber_pipeline.py.
Run:  python src/make_plots.py [folder]   (default folder: outputs; needs: pip install matplotlib)
Reads  <folder>/summary_*.csv   Writes  <folder>/plots/*.png
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs")
OUT = RES / "plots"
OUT.mkdir(exist_ok=True)

EST_ORDER = ["moments", "ellipse", "moments_3d", "ellipse_3d", "structure_tensor"]
EST_LABEL = {"moments": "Moments (2D)", "ellipse": "Ellipse fit (2D)",
             "moments_3d": "Moments + tilt (3D)", "ellipse_3d": "Ellipse + tilt (3D)",
             "structure_tensor": "Structure tensor"}
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

FAMILIES = [  # (title, regex, x label)
    ("Gaussian noise", r"^gaussian_sigma([\d.]+)$", "sigma"),
    ("Speckle noise", r"^speckle_var([\d.]+)$", "variance"),
    ("Motion blur", r"^motion_blur_k([\d.]+)$", "kernel size"),
    ("Illumination gradient", r"^illumination_([\d.]+)$", "strength"),
    ("Mask erosion", r"^mask_erosion_k([\d.]+)$", "kernel size"),
    ("Mask dilation", r"^mask_dilation_k([\d.]+)$", "kernel size"),
]


def family_series(df, pattern):
    rows = []
    for cond in df.index:
        m = re.match(pattern, cond)
        if m:
            rows.append((float(m.group(1)), cond))
    rows.sort()
    return rows


# ---------- Fig 1: RQ1 clean accuracy ----------
rq1 = pd.read_csv(RES / "summary_RQ1_clean.csv", index_col=0).reindex(EST_ORDER)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, col, title in zip(ax, ["inplane_err_mean", "err_3comp_mean"],
                         ["In-plane tensor error", "Full 3-component tensor error"]):
    a.bar([EST_LABEL[e] for e in rq1.index], rq1[col],
          color=["#8da0cb", "#8da0cb", "#66c2a5", "#66c2a5", "#bbbbbb"])
    a.set_title(title + " (clean images)")
    a.set_ylabel("mean error")
    a.tick_params(axis="x", rotation=30)
    for i, v in enumerate(rq1[col]):
        a.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
fig.suptitle("RQ1: accuracy on clean images")
fig.tight_layout()
fig.savefig(OUT / "fig1_RQ1_clean_accuracy.png")
plt.close(fig)

# ---------- Fig 2: RQ2 error vs degradation level ----------
rq2 = pd.read_csv(RES / "summary_RQ2_degradation_3comp.csv", index_col=0)
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
for a, (title, pat, xl) in zip(axes.ravel(), FAMILIES):
    series = family_series(rq2, pat)
    xs = [0.0] + [x for x, _ in series]
    for est in EST_ORDER:
        if est not in rq2.columns:
            continue
        ys = [rq2.loc["clean", est]] + [rq2.loc[c, est] for _, c in series]
        a.plot(range(len(xs)), ys, marker="o", label=EST_LABEL[est])
    a.set_xticks(range(len(xs)))
    a.set_xticklabels(["clean"] + [f"{x:g}" for x, _ in series])
    a.set_title(title)
    a.set_xlabel(xl)
axes[0, 0].set_ylabel("3-component tensor error")
axes[1, 0].set_ylabel("3-component tensor error")
axes[0, 0].legend(fontsize=7)
fig.suptitle("RQ2: tensor error vs degradation level (baseline pipeline)")
fig.tight_layout()
fig.savefig(OUT / "fig2_RQ2_degradation_curves.png")
plt.close(fig)

# ---------- Fig 3: RQ3 stages - segmentation vs tensor ----------
st = pd.read_csv(RES / "summary_RQ3_stages.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
colors = {"gaussian": "#1f77b4", "speckle": "#ff7f0e", "motion": "#2ca02c",
          "illumination": "#9467bd", "mask_erosion": "#d62728", "mask_dilation": "#8c564b",
          "clean": "#000000"}
def col_for(c):
    for k, v in colors.items():
        if c.startswith(k):
            return v
    return "gray"
clean_err = st.loc["clean", "err_3component"]
for c, r in st.iterrows():
    ax[0].scatter(r["seg_iou_vs_clean"], r["err_3component"], color=col_for(c), s=45)
    if r["seg_iou_vs_clean"] < 0.985 or abs(r["err_3component"] - clean_err) > 0.004:
        ax[0].annotate(c.replace("_", " "), (r["seg_iou_vs_clean"], r["err_3component"]),
                       fontsize=6, xytext=(3, 3), textcoords="offset points")
ax[0].axhline(clean_err, color="k", ls="--", lw=0.8)
ax[0].set_xlabel("Stage 1: segmentation IoU vs clean mask (lower = more damage)")
ax[0].set_ylabel("Final 3-component tensor error")
ax[0].set_title("Segmentation damage vs final error (dashed = clean error)")
ax[0].invert_xaxis()
sel = st.sort_values("seg_iou_vs_clean")
y = range(len(sel))
ax[1].barh([i + 0.2 for i in y], 1 - sel["seg_iou_vs_clean"], height=0.4, color="#e08a8a",
           label="segmentation loss (1 - IoU)")
ax[1].barh([i - 0.2 for i in y], sel["err_3component"] - clean_err, height=0.4, color="#4c72b0",
           label="change in tensor error vs clean")
ax[1].axvline(0, color="k", lw=0.8)
ax[1].set_yticks(list(y))
ax[1].set_yticklabels([c.replace("_", " ") for c in sel.index], fontsize=7)
ax[1].set_title("Loss at segmentation stage vs change in final tensor error")
ax[1].legend(fontsize=7)
fig.suptitle("RQ3a: where does the loss occur? (moments + tilt estimator)")
fig.tight_layout()
fig.savefig(OUT / "fig3_RQ3_stage_analysis.png")
plt.close(fig)

# ---------- Fig 4: RQ3b preprocessing recovery ----------
rec = pd.read_csv(RES / "summary_RQ3_recovery.csv", index_col=0)
rec = rec.sort_values("degradation_cost", ascending=False)
fig, ax = plt.subplots(figsize=(11, 5))
x = range(len(rec))
w = 0.38
ax.bar([i - w / 2 for i in x], rec["err_baseline"], w, label="degraded (no preprocessing)", color="#d9534f")
ax.bar([i + w / 2 for i in x], rec["err_preproc"], w, label="with targeted preprocessing", color="#5bc0de")
ax.axhline(rec["err_clean"].iloc[0], color="k", ls="--", lw=1, label="clean image error")
ax.set_xticks(list(x))
ax.set_xticklabels([c.replace("_", "\n") for c in rec.index], fontsize=6)
ax.set_ylabel("3-component tensor error")
ax.set_title("RQ3b: does targeted preprocessing recover accuracy?\n"
             "(erosion/dilation recovery is an oracle: it undoes the exact damage)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig4_RQ3_preprocessing_recovery.png")
plt.close(fig)

print("Saved figures to", OUT.resolve())
for p in sorted(OUT.glob("*.png")):
    print(" -", p.name)
