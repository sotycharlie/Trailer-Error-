# Classical Image Processing for Fiber Orientation Tensor Estimation

Course project for **GACS-7205 Digital Image Processing**, University of Winnipeg.
Author: Sotonye Evelyn Charles.

## 1. Project description
Short-fiber-reinforced polymers owe their strength and stiffness to how the fibers are
oriented. This project estimates the **second-order fiber orientation tensor** of a micrograph
using only classical image processing (thresholding, morphology, connected components,
contours, ellipse fitting, image moments, structure tensor), and compares it with the
**analytical ground truth** shipped with a synthetic dataset. Because the synthetic images are
noise-free by design, controlled degradations can be applied and any loss of accuracy can be
attributed to the specific degradation.

## 2. Research questions
- **RQ1** How accurately does a classical pipeline recover orientation tensors from clean micrographs?
- **RQ2** How does accuracy degrade under Gaussian and speckle noise, motion blur, uneven
  illumination and binarization error (mask erosion/dilation)?
- **RQ3** Which stage (segmentation, component detection, orientation, tensor) is most
  vulnerable, and does targeted preprocessing recover accuracy?

## 3. Repository structure
```
.
├── README.md
├── LICENSE                     MIT (code only; the dataset has its own license)
├── requirements.txt            Python dependencies
├── .gitignore
├── src/
│   ├── fiber_pipeline.py       main experiment: degradations, estimators, tensor, metrics, summaries
│   ├── make_plots.py           builds report figures from the summary CSVs
│   └── check_gt.py             checks how the dataset's tensor is built (axis convention)
├── scripts/
│   └── run_slurm.sh            template for running the full dataset on a SLURM cluster
├── data/
│   ├── README.md               dataset source, license, expected format, download steps
│   └── sample/                 10 image/CSV pairs for a quick test
└── results/
    └── summary_25000/          summary tables and figures from the 25,000-image run
```
Generated outputs go to `outputs/` (or the folder given by `--out`), which is git-ignored.

## 4. Requirements
- Python 3.9 or newer
- `numpy`, `pandas`, `opencv-python`, `matplotlib` (minimum versions in `requirements.txt`)
- No GPU is needed. Memory use is low because results are streamed to disk.

## 5. Installation
Windows (PowerShell):
```powershell
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
pip install -r requirements.txt
```
Linux / macOS / cluster:
```bash
git clone <repository-url> && cd <repository-folder>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 6. Data
**Dataset:** Fully Annotated Synthetic dataset (FAS-DS), 55,092 micrographs of short-fiber
polymer microstructures with per-fiber geometry and analytical orientation tensors.
Zenodo DOI [10.5281/zenodo.17856003](https://doi.org/10.5281/zenodo.17856003), licensed CC BY 4.0.

The full dataset (about 3 GB) is **not** stored in this repository. `data/sample/` holds 10
pairs for testing. To get the rest, follow `data/README.md`.

**Expected format:** a folder of `<name>.jpg` + `<name>.csv` pairs (same stem). The CSV needs
the columns `a_xx`, `a_yy`, `a_zz`.

## 7. How to run
All commands are run from the repository root.

**Step 1 - quick check on the sample images (about a minute):**
```bash
python src/fiber_pipeline.py --test
```
This prints the RQ1/RQ2/RQ3 tables and writes `outputs/TEST_RESULTS.csv` plus `outputs/summary_*.csv`.

**Step 2 - a random subset of the dataset** (the proposal's 5,000-image experiment):
```bash
python src/fiber_pipeline.py --run --n 5000 --data-dir data/full
```
**Step 3 - the full dataset** (use a cluster or leave it running; see Runtime below):
```bash
python src/fiber_pipeline.py --run --n 55092 --data-dir data/full --out outputs_full --workers 16
# interrupted? run the same command again with --resume to continue where it stopped
```
On SLURM: edit and submit `scripts/run_slurm.sh` (`sbatch scripts/run_slurm.sh`). The cluster's
compute nodes may have no internet, so download the data on the login node first.

**Step 4 - figures:**
```bash
python src/make_plots.py outputs        # or outputs_full
```
**Optional - re-create the summary tables from an existing results file:**
```bash
python src/fiber_pipeline.py --summarize outputs/SUBSET_RESULTS.csv
```
**Optional - check the tensor convention against the per-fiber CSV columns:**
```bash
python src/check_gt.py --data-dir data/full --n 300
```

## 8. Inputs, outputs and parameters
**Command-line options (`fiber_pipeline.py`)**

| Option | Default | Meaning |
|---|---|---|
| `--test` / `--run` / `--summarize CSV` | required (one) | 10-image check / process `--n` images / rebuild tables |
| `--data-dir` | `data/sample` | folder with the image/CSV pairs |
| `--n` | 5000 | images to process (a random subset; `n` = dataset size runs everything) |
| `--out` | `outputs` | output folder |
| `--workers` | CPUs granted by SLURM, else up to 8 | parallel processes |
| `--resume` | off | skip images already present in the results file |
| `--chunk-rows` | 1,000,000 | rows per chunk when summarizing (memory control) |

**Key constants (top of `src/fiber_pipeline.py`)**

| Constant | Value | Meaning |
|---|---|---|
| `RANDOM_SEED` | 42 | fixes the image subset and the noise, so runs are reproducible |
| `GAUSSIAN_SIGMAS` | 5, 10, 20, 40, 80 | 5/10/20 are the proposal levels; 40 and 80 are extended |
| `SPECKLE_VARIANCES` | 0.01, 0.05, 0.1, 0.3 | 0.3 is extended |
| `BLUR_KERNELS` | 3, 5, 7, 11 | horizontal motion blur; 11 is extended |
| `ILLUMINATION_STRENGTHS` | 0.3, 0.6 | brightness lost across the image width |
| `MORPH_KERNELS` | 3, 5 | mask erosion/dilation ("binarization error") |
| `MIN_COMPONENT_AREA` | 50 px² | smallest component kept as a fiber |

**Outputs (in `--out`)**

| File | Content |
|---|---|
| `SUBSET_RESULTS.csv` / `FULL_DATASET_RESULTS.csv` / `TEST_RESULTS.csv` | one row per image x condition x variant x estimator: predicted tensor, ground truth, errors, IoU, angle error, counts |
| `summary_RQ1_clean.csv` | clean-image error per estimator (mean, std, median) |
| `summary_RQ2_degradation.csv`, `..._3comp.csv` | mean in-plane and full 3-component error for every degradation |
| `summary_RQ3_stages.csv` | per-stage metrics: segmentation IoU, count ratio, match rate, angle error, tensor error |
| `summary_RQ3_recovery.csv` | error before/after targeted preprocessing, and the share of the lost accuracy recovered |
| `plots/*.png` | four report figures |

**Estimators:** `moments` and `ellipse` (2D, from per-fiber orientation), `structure_tensor`
(image gradients, no segmentation), and `moments_3d` / `ellipse_3d`, which also estimate each
fiber's out-of-plane tilt from the ellipse's minor/major axis ratio (`sin(beta)` = ratio).

**Error metrics:** `err_inplane` is the distance between the in-plane parts of the predicted and
true tensors after normalizing each to sum to 1. `err_3component` is the Euclidean distance
over all three tensor components (`a_xx`, `a_yy`, `a_zz`).

## 9. Example results
Final experiment: **25,000 randomly selected images** (seed 42), 20 image conditions each.
Produced with an earlier revision of `fiber_pipeline.py` whose processing is identical to the
current one (the current revision only changed how results are saved and summarized). Tables
and figures are in `results/summary_25000/`.

**RQ1 - clean images**

| Estimator | In-plane error (mean) | 3-component error (mean) |
|---|---|---|
| `moments` (2D) | 0.0206 | 0.0698 |
| `ellipse` (2D) | 0.0200 | 0.0704 |
| `moments_3d` | 0.0167 | 0.0505 |
| `ellipse_3d` | 0.0168 | 0.0425 |
| `structure_tensor` | 0.0430 | 0.0785 |

**RQ2 / RQ3 - main findings** (`moments_3d`, 3-component error; clean = 0.0505)
- Gaussian noise up to sigma = 80 raises the error only to 0.0517, speckle up to variance 0.3
  to 0.0524, and the illumination gradients do not raise it at all (0.0502 and 0.0474).
- Mask dilation hurts most (k=3: 0.0927, k=5: 0.1314); motion blur grows with the kernel
  (k=7: 0.0691, k=11: 0.0941).
- Segmentation takes much more damage than the final tensor: mask errors drop IoU to about
  0.59-0.79, while the tensor error moves far less, because errors average out over about 100 fibers.
- Targeted preprocessing recovers about 39-44% of the loss for mask dilation and 14-67% for
  motion blur. For noise there is no loss to recover, and the median filter slightly worsens
  the result. The erosion/dilation recovery is an oracle that undoes the exact damage, so it is
  an upper bound.

## 10. Runtime
The 5,000-image run took about 23 minutes with 4 worker processes. Cost scales linearly with
the number of images, so the full 55,092 images should take on the order of 4 hours on 4
workers and less on a many-core node (an estimate; the streaming version has not been timed on
the full dataset). The results file for the full dataset is a few GB.

## 11. Known limitations
- Fibers are only about 5-12 px wide, so the minor axis (and hence the out-of-plane estimate)
  is sensitive to boundary changes. The 3D estimators are noticeably less robust to mask dilation.
- About a quarter of fibers are at least half cut off by the image border, but the ground
  truth counts them all. Part of the remaining clean-image error therefore cannot be removed by
  any image-based method.
- Stage-level metrics (IoU, angle error, match rate) use the pipeline's own clean segmentation as
  the reference, not ground-truth masks. Matching is nearest-centroid, not one-to-one, and
  `detect_ratio` is a count ratio, not a measure of correct detections.
- Images are JPG although the dataset is described as binary; compression acts as a small
  degradation even in the "clean" condition.
- The tilt estimate assumes `sin(beta)` equals the minor/major axis ratio, which follows from the
  dataset's geometry (`aspect_ratio = 1/sin(beta)` in the CSV) but was validated only indirectly,
  through the improvement in 3-component error.
- The extended degradation levels (sigma 40/80, speckle 0.3, blur k=11) go beyond the project proposal.
- Degradations are synthetic and simplified; results may not transfer directly to real micrographs.

## 12. Acknowledgments and citation
Dataset: C. García-Gascón, J. Bas-Bolufer, P. Castelló-Pedrero and J. A. García-Manrique,
"Intelligent Manufacturing: A Fully Annotated Synthetic Dataset for Fiber Orientation
Estimation", *Scientific Data* 13, 1166 (2026), doi:10.1038/s41597-026-07439-1; data at Zenodo,
doi:10.5281/zenodo.17856003 (CC BY 4.0).

Code: MIT License, see `LICENSE`.
