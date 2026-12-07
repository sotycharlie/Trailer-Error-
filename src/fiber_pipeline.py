"""
Classical digital image processing for fiber orientation tensor estimation
from synthetic micrographs (GACS-7205 course project).

What it does
  For every image it builds the "clean" condition plus controlled degradations
  (Gaussian noise, speckle, motion blur, illumination gradient, mask erosion/dilation),
  segments the fibers (Otsu + connected components), estimates fiber orientation with
  five estimators (moments, ellipse fit, structure tensor, and 3D versions of the first
  two that also estimate out-of-plane tilt from the ellipse aspect ratio), builds a
  second-order orientation tensor and compares it with the dataset's analytical tensor.
  A second pass applies targeted preprocessing to measure how much accuracy it recovers.

Data layout expected in --data-dir:  <name>.jpg  and  <name>.csv  (same stem, same folder).
The CSV must contain columns a_xx, a_yy, a_zz (one row per fiber; tensor repeated).

Usage (run from the repository root)
  python src/fiber_pipeline.py --test                              # 10 sample images
  python src/fiber_pipeline.py --run --n 5000 --data-dir <folder>  # random subset
  python src/fiber_pipeline.py --run --n 55092 --data-dir <folder> --out outputs_full --workers 32
  python src/fiber_pipeline.py --run --n 55092 --data-dir <folder> --out outputs_full --resume
  python src/fiber_pipeline.py --summarize outputs/SUBSET_RESULTS.csv

See README.md for details.
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# -------------------- SETTINGS --------------------

def default_workers():
    """Use the CPUs granted by SLURM if present, otherwise leave one core free (max 8)."""
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        if os.environ.get(var):
            return max(1, int(os.environ[var]))
    return max(1, min(8, (os.cpu_count() or 2) - 1))


IMAGE_DIR = Path("data") / "sample"      # overridden by --data-dir (set in each worker too)
OUTPUT_DIR = Path("outputs")             # overridden by --out
RANDOM_SEED = 42
TEST_IMAGE_COUNT = 10
WORKERS = default_workers()

# Degradation levels (from the proposal)
# Proposal levels first; the last value of each list is an EXTENDED (harsher) level.
GAUSSIAN_SIGMAS = [5, 10, 20, 40, 80]
SPECKLE_VARIANCES = [0.01, 0.05, 0.1, 0.3]
BLUR_KERNELS = [3, 5, 7, 11]
HEAVY_NOISE_SIGMA = 40                   # sigma/variance at or above this = "noise_heavy"
HEAVY_SPECKLE_VAR = 0.3
ILLUMINATION_STRENGTHS = [0.3, 0.6]     # fraction of brightness lost across the width
MORPH_KERNELS = [3, 5]                  # binarization error (mask erosion/dilation)

# px^2. Fibers standing perpendicular to the image appear as small circles
# (~pi*6^2 = 113 px^2), so 150 deleted them. 50 keeps them but still rejects specks.
MIN_COMPONENT_AREA = 50
MATCH_DISTANCE = 20.0                   # px, centroid matching to reference fibers

# Dataset convention (verified from the per-fiber CSV columns):
#   a_xx = OUT-OF-PLANE share  = mean(sin^2 beta)           (beta = tilt out of the image)
#   a_yy = in-plane share along image x-axis  = mean(cos^2 beta * cos^2 theta)
#   a_zz = in-plane share along image y-axis  = mean(cos^2 beta * sin^2 theta)
# theta = in-plane angle of the fiber measured from the image x-axis.


# -------------------- DATASET READING --------------------

def find_image_csv_pairs(image_dir):
    """Sorted stems that have both <stem>.jpg and <stem>.csv in image_dir."""
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Could not find data folder: {image_dir.resolve()} "
                                "(see data/README.md for how to get the data)")
    pairs = [p.stem for p in sorted(image_dir.glob("*.jpg"))
             if (image_dir / f"{p.stem}.csv").exists()]
    if not pairs:
        raise FileNotFoundError(f"No .jpg/.csv pairs found in {image_dir.resolve()}")
    return pairs


def read_ground_truth(csv_path):
    data = pd.read_csv(csv_path)
    required = {"a_xx", "a_yy", "a_zz"}
    if not required.issubset(data.columns):
        raise ValueError(f"{csv_path.name} needs columns {required}; has {list(data.columns)}")
    row = data.iloc[0]
    return float(row["a_xx"]), float(row["a_yy"]), float(row["a_zz"]), int(len(data))


# -------------------- SEGMENTATION --------------------

def segment_fibers(gray):
    """Otsu threshold, polarity from image border, light morphological opening."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    thr, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
    border_bright = float(np.mean(border)) > thr
    ttype = cv2.THRESH_BINARY_INV if border_bright else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, thr, 255, ttype)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


# -------------------- DEGRADATIONS (RQ2) --------------------

def make_conditions(gray, seed):
    """Return list of (condition_name, family, degraded_image)."""
    rng = np.random.default_rng(seed)
    g = gray.astype(np.float32)
    out = [("clean", "clean", gray)]

    for s in GAUSSIAN_SIGMAS:
        noisy = np.clip(g + rng.normal(0, s, g.shape), 0, 255).astype(np.uint8)
        fam = "noise_heavy" if s >= HEAVY_NOISE_SIGMA else "noise"
        out.append((f"gaussian_sigma{s}", fam, noisy))

    for v in SPECKLE_VARIANCES:
        n = rng.normal(0, np.sqrt(v), g.shape)
        spk = np.clip(g + g * n, 0, 255).astype(np.uint8)
        fam = "noise_heavy" if v >= HEAVY_SPECKLE_VAR else "noise"
        out.append((f"speckle_var{v}", fam, spk))

    for k in BLUR_KERNELS:
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1.0 / k
        out.append((f"motion_blur_k{k}", "blur", cv2.filter2D(gray, -1, kern)))

    w = gray.shape[1]
    ramp = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    for s in ILLUMINATION_STRENGTHS:
        ill = np.clip(g * (1.0 - s * ramp), 0, 255).astype(np.uint8)
        out.append((f"illumination_{s}", "illumination", ill))

    # Binarization error: erode/dilate the *foreground mask* (polarity independent)
    base_mask = segment_fibers(gray)
    for k in MORPH_KERNELS:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out.append((f"mask_erosion_k{k}", "erosion", cv2.erode(base_mask, se)))
        out.append((f"mask_dilation_k{k}", "dilation", cv2.dilate(base_mask, se)))
    return out


# -------------------- PREPROCESSING (RQ3 recovery) --------------------

def preprocess(img, family):
    """Targeted correction matched to each degradation family."""
    if family == "noise":                      # gentle: fibers are only ~5 px wide
        return cv2.medianBlur(img, 3)
    if family == "noise_heavy":
        return cv2.medianBlur(img, 5)
    if family == "blur":                       # unsharp mask
        soft = cv2.GaussianBlur(img, (0, 0), 2)
        return cv2.addWeighted(img, 2.5, soft, -1.5, 0)
    if family == "illumination":               # flat-field correction
        bg = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 60) + 1.0
        flat = img.astype(np.float32) / bg
        return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def postprocess_binary(binary, condition):
    """Oracle inverse of the mask erosion/dilation (upper bound; real error is unknown)."""
    if condition.startswith("mask_erosion_k") or condition.startswith("mask_dilation_k"):
        k = int(condition.split("_k")[1])
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if "erosion" in condition:
            return cv2.dilate(binary, se)
        return cv2.erode(binary, se)
    return binary


# -------------------- ORIENTATION ESTIMATORS (RQ1) --------------------

def moments_estimator(binary):
    """Connected components + second central moments. Returns (angles, centroids)."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    angles, centroids, ratios = [], [], []
    for l in range(1, n):
        if stats[l, cv2.CC_STAT_AREA] < MIN_COMPONENT_AREA:
            continue
        x, y, w, h = (stats[l, cv2.CC_STAT_LEFT], stats[l, cv2.CC_STAT_TOP],
                      stats[l, cv2.CC_STAT_WIDTH], stats[l, cv2.CC_STAT_HEIGHT])
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == l)
        if len(xs) < 5:
            continue
        dx, dy = xs - xs.mean(), ys - ys.mean()
        mu20, mu02, mu11 = np.mean(dx * dx), np.mean(dy * dy), np.mean(dx * dy)
        ang = np.degrees(0.5 * np.arctan2(2 * mu11, mu20 - mu02)) % 180.0
        root = np.sqrt((mu20 - mu02) ** 2 + 4 * mu11 ** 2)
        lam_max, lam_min = (mu20 + mu02 + root) / 2, (mu20 + mu02 - root) / 2
        ratio = float(np.sqrt(max(lam_min, 0.0) / lam_max)) if lam_max > 0 else 1.0
        angles.append(ang)
        centroids.append(cents[l])
        ratios.append(min(ratio, 1.0))
    return (np.array(angles), np.array(centroids).reshape(-1, 2), np.array(ratios))


def ellipse_estimator(binary):
    """Contours + cv2.fitEllipse. Returns (angles, centers)."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    angles, centers, ratios = [], [], []
    for c in contours:
        if len(c) < 5 or cv2.contourArea(c) < MIN_COMPONENT_AREA:
            continue
        (cx, cy), (a, b), ang = cv2.fitEllipse(c)
        major = ang if a >= b else ang + 90.0      # OpenCV angle belongs to 1st axis
        angles.append(major % 180.0)
        centers.append((cx, cy))
        ratios.append(min(a, b) / max(a, b) if max(a, b) > 0 else 1.0)
    return (np.array(angles), np.array(centers).reshape(-1, 2), np.array(ratios))


def structure_tensor_estimator(gray):
    """Image-level structure tensor (no segmentation). Returns (a_xx, a_yy, a_zz).
    Gradients are perpendicular to fibers, so the fiber-direction tensor is
    I - J/tr(J): share along image x = Jyy/tr (-> a_yy), along image y = Jxx/tr (-> a_zz).
    Purely in-plane, so a_xx = 0."""
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy = float(np.mean(gx * gx)), float(np.mean(gy * gy))
    tr = jxx + jyy
    if tr <= 0:
        return np.nan, np.nan, np.nan
    return 0.0, jyy / tr, jxx / tr


def tensor_from_angles(angles):
    if len(angles) == 0:
        return np.nan, np.nan, np.nan
    r = np.radians(angles)
    return 0.0, float(np.mean(np.cos(r) ** 2)), float(np.mean(np.sin(r) ** 2))


def tensor_from_angles_3d(angles, ratios):
    """3D tensor. minor/major axis ratio of the cross-section ellipse = sin(beta),
    beta = tilt out of the image plane. So
    a_xx = mean(sin^2 beta) = mean(ratio^2)   (out-of-plane)
    a_yy = mean(cos^2 beta * cos^2 theta),  a_zz = mean(cos^2 beta * sin^2 theta)."""
    if len(angles) == 0:
        return np.nan, np.nan, np.nan
    r = np.radians(angles)
    sin2_beta = np.clip(ratios, 0.0, 1.0) ** 2
    cos2_beta = 1.0 - sin2_beta
    return (float(np.mean(sin2_beta)),
            float(np.mean(cos2_beta * np.cos(r) ** 2)),
            float(np.mean(cos2_beta * np.sin(r) ** 2)))


# -------------------- METRICS (RQ3 stage-level) --------------------

def iou(a, b):
    a, b = a > 0, b > 0
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else np.nan


def angle_error_vs_reference(angles, centers, ref_angles, ref_centers):
    """Match to reference fibers by nearest centroid; return (MAE deg, match rate)."""
    if len(angles) == 0 or len(ref_angles) == 0:
        return np.nan, 0.0
    d = np.linalg.norm(centers[:, None, :] - ref_centers[None, :, :], axis=2)
    j = d.argmin(axis=1)
    ok = d[np.arange(len(j)), j] < MATCH_DISTANCE
    if not ok.any():
        return np.nan, 0.0
    diff = np.abs(angles[ok] - ref_angles[j[ok]])
    diff = np.minimum(diff, 180.0 - diff)
    return float(diff.mean()), float(ok.mean())


def tensor_errors(pxx, pyy, gt, pzz=0.0):
    gxx, gyy, gzz = gt
    err3 = np.sqrt((pxx - gxx) ** 2 + (pyy - gyy) ** 2 + (pzz - gzz) ** 2) \
        if np.isfinite(pxx) else np.nan
    s = gyy + gzz                      # in-plane components are a_yy and a_zz
    p_s = pyy + pzz
    if np.isfinite(pyy) and s > 1e-9 and p_s > 1e-9:
        err_ip = float(np.sqrt((pyy / p_s - gyy / s) ** 2 + (pzz / p_s - gzz / s) ** 2))
    else:
        err_ip = np.nan
    return err_ip, err3


# -------------------- PER-IMAGE PROCESSING --------------------

def run_pipeline(img, family, condition, variant):
    """Returns binary mask and the structure-tensor input image."""
    if variant == "preproc":
        img = preprocess(img, family)
    binary = segment_fibers(img)
    if variant == "preproc":
        binary = postprocess_binary(binary, condition)
    return binary, img


def process_one_image(filename):
    image_path = IMAGE_DIR / f"{filename}.jpg"
    csv_path = IMAGE_DIR / f"{filename}.csv"
    try:
        gxx, gyy, gzz, gt_count = read_ground_truth(csv_path)
        gt = (gxx, gyy, gzz)
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("OpenCV could not read the image.")

        # Reference = clean segmentation + clean moments angles (for stage metrics)
        ref_binary = segment_fibers(gray)
        ref_angles, ref_centers, _ = moments_estimator(ref_binary)

        seed = RANDOM_SEED + sum(ord(ch) for ch in filename)
        rows = []
        for condition, family, img in make_conditions(gray, seed):
            variants = ["baseline"] if family == "clean" else ["baseline", "preproc"]
            for variant in variants:
                binary, used_img = run_pipeline(img, family, condition, variant)
                stage_iou = iou(binary, ref_binary)

                m_ang, m_cen, m_rat = moments_estimator(binary)
                e_ang, e_cen, e_rat = ellipse_estimator(binary)
                s_xx, s_yy, s_zz = structure_tensor_estimator(used_img)

                results = {
                    "moments": (m_ang, m_cen, *tensor_from_angles(m_ang)),
                    "ellipse": (e_ang, e_cen, *tensor_from_angles(e_ang)),
                    "structure_tensor": (None, None, s_xx, s_yy, s_zz),
                    "moments_3d": (m_ang, m_cen, *tensor_from_angles_3d(m_ang, m_rat)),
                    "ellipse_3d": (e_ang, e_cen, *tensor_from_angles_3d(e_ang, e_rat)),
                }
                for est, (ang, cen, pxx, pyy, pzz) in results.items():
                    err_ip, err3 = tensor_errors(pxx, pyy, gt, pzz)
                    if ang is not None:
                        mae, match = angle_error_vs_reference(ang, cen, ref_angles, ref_centers)
                        n_det = len(ang)
                    else:
                        mae, match, n_det = np.nan, np.nan, np.nan
                    rows.append({
                        "filename": filename, "condition": condition, "family": family,
                        "variant": variant, "estimator": est,
                        "gt_fiber_count": gt_count, "n_fibers_detected": n_det,
                        "detect_ratio": n_det / gt_count if gt_count else np.nan,
                        "seg_iou_vs_clean": stage_iou,
                        "angle_mae_deg": mae, "match_rate": match,
                        "gt_a_xx": gxx, "gt_a_yy": gyy, "gt_a_zz": gzz,
                        "pred_a_xx": pxx, "pred_a_yy": pyy, "pred_a_zz": pzz,
                        "err_inplane": err_ip, "err_3component": err3,
                    })
        return rows
    except Exception as exc:
        return [{"filename": filename, "condition": "ERROR", "error_message": str(exc)}]


# -------------------- RUN MODES (streaming: low memory) --------------------

COLUMNS = ["filename", "condition", "family", "variant", "estimator", "gt_fiber_count",
           "n_fibers_detected", "detect_ratio", "seg_iou_vs_clean", "angle_mae_deg",
           "match_rate", "gt_a_xx", "gt_a_yy", "gt_a_zz", "pred_a_xx", "pred_a_yy",
           "pred_a_zz", "err_inplane", "err_3component", "error_message"]
FLUSH_EVERY = 50          # images per write
CHUNK_ROWS = 1_000_000    # rows per chunk when summarizing


def _init_worker(image_dir):
    """Runs once in every worker process. The data folder is passed explicitly because on
    Windows (and macOS) workers are started fresh and would not see a global set in main()."""
    global IMAGE_DIR
    IMAGE_DIR = Path(image_dir)
    cv2.setNumThreads(1)      # 1 OpenCV thread per worker: avoids oversubscription on many cores


def run_images(image_names, output_file, image_dir, workers, resume=False):
    """Results are APPENDED to the CSV every FLUSH_EVERY images and never kept in memory,
    so the full dataset fits. With resume=True, images already present in the results file
    are skipped, so an interrupted job (e.g. a cluster time limit) can be continued."""
    from multiprocessing import Pool

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{output_file}.csv"
    wrote_header = False
    if out_path.exists():
        if resume:
            done = set(pd.read_csv(out_path, usecols=["filename"], dtype=str)["filename"])
            todo = [n for n in image_names if n not in done]
            print(f"Resuming: {len(image_names) - len(todo)} images already done, {len(todo)} left.")
            image_names, wrote_header = todo, True
        else:
            out_path.unlink()
    started, buffer = time.time(), []
    n_rows, n_err, err_msgs = 0, 0, {}
    print(f"Images: {len(image_names)} | workers: {workers} | min area: {MIN_COMPONENT_AREA}")
    print(f"Data: {Path(image_dir).resolve()}\nWriting to: {out_path.resolve()}")

    def flush():
        nonlocal buffer, wrote_header, n_rows
        if buffer:
            pd.DataFrame(buffer).reindex(columns=COLUMNS).to_csv(
                out_path, mode="a", header=not wrote_header, index=False)
            wrote_header = True
            n_rows += len(buffer)
            buffer = []

    if image_names:
        with Pool(processes=workers, initializer=_init_worker, initargs=(str(image_dir),)) as pool:
            for i, rows in enumerate(pool.imap(process_one_image, image_names, chunksize=2), start=1):
                for r in rows:
                    if r["condition"] == "ERROR":
                        n_err += 1
                        msg = r.get("error_message", "")
                        err_msgs[msg] = err_msgs.get(msg, 0) + 1
                buffer.extend(rows)
                if i % FLUSH_EVERY == 0 or i == len(image_names):
                    flush()
                if i % 500 == 0 or i == len(image_names):
                    print(f"{i}/{len(image_names)} done ({(time.time() - started) / 60:.1f} min)")
        flush()
    print(f"Saved {n_rows} new rows to {out_path.resolve()} | images with errors: {n_err}")
    for msg, c in list(err_msgs.items())[:5]:
        print(f"  {c}x {msg}")
    summarize(out_path)


# -------------------- SUMMARY TABLES (chunked, report-ready) --------------------

def _acc_add(acc, new):
    return new if acc is None else acc.add(new, fill_value=0)


def summarize(csv_path):
    csv_path = Path(csv_path)
    out = csv_path.parent
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    use = ["condition", "variant", "estimator", "err_inplane", "err_3component", "gt_a_zz",
           "seg_iou_vs_clean", "detect_ratio", "match_rate", "angle_mae_deg"]
    stage_cols = ["seg_iou_vs_clean", "detect_ratio", "match_rate", "angle_mae_deg", "err_3component"]

    clean_parts, rq2_s, rq2_c, st_s, st_c, rc_s, rc_c = [], None, None, None, None, None, None
    for ch in pd.read_csv(csv_path, usecols=use, chunksize=CHUNK_ROWS):
        ch = ch[ch["condition"] != "ERROR"]
        clean_parts.append(ch[ch["condition"] == "clean"][
            ["estimator", "err_inplane", "err_3component", "gt_a_zz"]])
        base = ch[ch["variant"] == "baseline"]
        g = base.groupby(["condition", "estimator"])[["err_inplane", "err_3component"]]
        rq2_s, rq2_c = _acc_add(rq2_s, g.sum()), _acc_add(rq2_c, g.count())
        g = base[base["estimator"] == "moments_3d"].groupby("condition")[stage_cols]
        st_s, st_c = _acc_add(st_s, g.sum()), _acc_add(st_c, g.count())
        sub = ch[(ch["estimator"] == "moments_3d") & (ch["variant"].isin(["baseline", "preproc"]))]
        g = sub.groupby(["condition", "variant"])[["err_3component", "seg_iou_vs_clean"]]
        rc_s, rc_c = _acc_add(rc_s, g.sum()), _acc_add(rc_c, g.count())

    # RQ1
    clean = pd.concat(clean_parts)
    rq1 = clean.groupby("estimator").apply(
        lambda g: pd.Series({
            "n": len(g),
            "inplane_err_mean": g["err_inplane"].mean(),
            "inplane_err_std": g["err_inplane"].std(),
            "inplane_err_median": g["err_inplane"].median(),
            "err_3comp_mean": g["err_3component"].mean(),
            "gt_a_zz_mean": g["gt_a_zz"].mean(),
        })).round(4)
    print("\n=== RQ1: clean-image accuracy ===\n", rq1)
    rq1.to_csv(out / "summary_RQ1_clean.csv")

    # RQ2
    rq2_mean = rq2_s / rq2_c
    rq2 = rq2_mean["err_inplane"].unstack("estimator").round(4)
    print("\n=== RQ2: mean in-plane tensor error (baseline) ===\n", rq2)
    rq2.to_csv(out / "summary_RQ2_degradation.csv")
    rq2_3 = rq2_mean["err_3component"].unstack("estimator").round(4)
    print("\n=== RQ2: mean 3-component tensor error (baseline) ===\n", rq2_3)
    rq2_3.to_csv(out / "summary_RQ2_degradation_3comp.csv")

    # RQ3a
    stage = (st_s / st_c).round(4)
    print("\n=== RQ3a: stage-level metrics (moments_3d, baseline) ===\n"
          "seg_iou: segmentation | detect_ratio/match_rate: component stage |"
          " angle_mae: orientation stage | err_3component: final tensor\n", stage)
    stage.to_csv(out / "summary_RQ3_stages.csv")

    # RQ3b
    rc = rc_s / rc_c
    e, u = rc["err_3component"].unstack("variant"), rc["seg_iou_vs_clean"].unstack("variant")
    rec = pd.DataFrame({"err_baseline": e["baseline"], "err_preproc": e["preproc"],
                        "iou_baseline": u["baseline"], "iou_preproc": u["preproc"]}).dropna()
    clean_err = float(clean[clean["estimator"] == "moments_3d"]["err_3component"].mean())
    rec["err_clean"] = clean_err
    rec["degradation_cost"] = rec["err_baseline"] - clean_err
    rec["error_reduction_pct"] = 100 * (rec["err_baseline"] - rec["err_preproc"]) / rec["err_baseline"]
    lost = rec["degradation_cost"].where(rec["degradation_cost"] > 0.003)
    rec["share_of_loss_recovered_pct"] = 100 * (rec["err_baseline"] - rec["err_preproc"]) / lost
    rec = rec.round(4)
    print("\n=== RQ3b: preprocessing recovery (moments_3d, 3-component error) ===\n", rec)
    rec.to_csv(out / "summary_RQ3_recovery.csv")
    print(f"\nSummary CSVs written to {out.resolve()}")


# -------------------- MAIN --------------------

def main():
    global OUTPUT_DIR, CHUNK_ROWS
    ap = argparse.ArgumentParser(description="Fiber orientation tensor estimation pipeline")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="quick check on 10 images")
    mode.add_argument("--run", action="store_true", help="process a random subset of --n images")
    mode.add_argument("--summarize", metavar="CSV", help="rebuild summary tables from a results CSV")
    ap.add_argument("--data-dir", default=str(IMAGE_DIR), help="folder with <name>.jpg/<name>.csv pairs")
    ap.add_argument("--n", type=int, default=5000, help="number of images for --run (default 5000)")
    ap.add_argument("--out", default=str(OUTPUT_DIR), help="output folder (default outputs/)")
    ap.add_argument("--workers", type=int, default=WORKERS, help="worker processes")
    ap.add_argument("--resume", action="store_true", help="skip images already in the results file")
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS, help="rows per chunk when summarizing")
    args = ap.parse_args()
    OUTPUT_DIR, CHUNK_ROWS = Path(args.out), args.chunk_rows

    if args.summarize:
        summarize(args.summarize)
        return

    pairs = find_image_csv_pairs(args.data_dir)
    print(f"Found {len(pairs)} matching JPG/CSV pairs in {args.data_dir}")
    rng = np.random.default_rng(RANDOM_SEED)           # fixed seed -> same subset every run
    if args.test:
        k = min(TEST_IMAGE_COUNT, len(pairs))
        name = "TEST_RESULTS"
    else:
        k = min(args.n, len(pairs))
        name = "FULL_DATASET_RESULTS" if k == len(pairs) else "SUBSET_RESULTS"
    sel = sorted(rng.choice(pairs, size=k, replace=False).tolist())
    run_images(sel, name, args.data_dir, args.workers, resume=args.resume)


if __name__ == "__main__":
    main()
