"""
Which formula reproduces the dataset's stored tensor (a_xx, a_yy, a_zz) from the per-fiber
columns, and how much of each image do the fibers actually fill?

This script is how the axis convention used in fiber_pipeline.py was established:
  a_yy matched exactly and a_xx / a_zz were swapped relative to a naive assumption, i.e.
  a_xx = out-of-plane share, a_yy / a_zz = in-plane shares.

Usage:  python src/check_gt.py --data-dir <folder> [--n 300]
Needs the per-fiber columns: phi, beta_deg, ellipse_area, intersection_area, a, b.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/sample")
ap.add_argument("--n", type=int, default=300, help="number of CSV files to check")
args = ap.parse_args()

files = sorted(Path(args.data_dir).glob("*.csv"))
if not files:
    raise SystemExit(f"No CSV files in {args.data_dir}")
rng = np.random.default_rng(0)
files = [files[i] for i in rng.choice(len(files), size=min(args.n, len(files)), replace=False)]


def tensor(df, hyp, mask=None):
    d = df if mask is None else df[mask]
    if len(d) == 0:
        return np.array([np.nan] * 3)
    beta, phi = np.radians(d["beta_deg"].to_numpy()), np.radians(d["phi"].to_numpy())
    px, py, pz = np.cos(beta) * np.cos(phi), np.cos(beta) * np.sin(phi), np.sin(beta)
    if hyp["swap"]:
        px, py = py, px
    w = np.ones(len(d)) if hyp["w"] == "equal" else d[hyp["w"]].to_numpy().astype(float)
    w = w / w.sum()
    return np.array([np.sum(w * px**2), np.sum(w * py**2), np.sum(w * pz**2)])


weights = ["equal", "ellipse_area", "intersection_area", "b"]
hyps = [{"swap": s, "w": w} for s in (False, True) for w in weights]
errs = {str(h): [] for h in hyps}
stats, data = [], []
for f in files:
    df = pd.read_csv(f)
    gt = df.iloc[0][["a_xx", "a_yy", "a_zz"]].to_numpy(float)
    data.append((df, gt))
    for h in hyps:
        errs[str(h)].append(np.abs(tensor(df, h) - gt))
    vis = df["intersection_area"] / df["ellipse_area"]
    stats.append({"n_fibers": len(df),
                  "frac_visible_area_lt50px": float((df["intersection_area"] < 50).mean()),
                  "frac_visible_area_lt150px": float((df["intersection_area"] < 150).mean()),
                  "frac_at_least_half_cut_off": float((vis < 0.5).mean()),
                  "median_minor_axis_px": float(df["a"].median()),
                  "median_beta_deg": float(df["beta_deg"].median()),
                  "frac_beta_gt20": float((df["beta_deg"] > 20).mean()),
                  "gt_a_zz": gt[2]})

print(f"Files checked: {len(files)}\n")
print("--- Which definition reproduces the stored a_xx, a_yy, a_zz? (mean abs diff) ---")
rows = [(float(np.nanmean(np.array(errs[str(h)]), axis=0).mean()), h,
         np.nanmean(np.array(errs[str(h)]), axis=0)) for h in hyps]
for tot, h, e in sorted(rows, key=lambda r: r[0]):
    print(f"swap={h['swap']!s:5} weight={h['w']:18} mean_abs_diff={tot:.5f}   "
          f"(xx={e[0]:.4f} yy={e[1]:.4f} zz={e[2]:.4f})")
print("\nNote: in the real dataset the best row has yy ~ 0 but xx and zz off by the SAME amount.\n"
      "That pattern means stored a_xx = out-of-plane share and stored a_zz = in-plane share\n"
      "(x and z swapped relative to this script's first guess); fiber_pipeline.py uses that mapping.")

print("\n--- Visibility of fibers in the image (averages over files) ---")
print(pd.DataFrame(stats).mean().round(3).to_string())
