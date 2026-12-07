# Data

The project uses the **Fully Annotated Synthetic dataset (FAS-DS)** of short-fiber
reinforced polymer micrographs.

| | |
|---|---|
| Source | Zenodo, DOI [10.5281/zenodo.17856003](https://doi.org/10.5281/zenodo.17856003) |
| Size | 55,092 images, about 3 GB in total |
| License | Creative Commons Attribution 4.0 (CC BY 4.0), as stated on the Zenodo record |
| Paper | C. García-Gascón, J. Bas-Bolufer, P. Castelló-Pedrero, J. A. García-Manrique, "Intelligent Manufacturing: A Fully Annotated Synthetic Dataset for Fiber Orientation Estimation", *Scientific Data* 13, 1166 (2026), doi:10.1038/s41597-026-07439-1 |

## Why the full dataset is not in this repository
It is about 3 GB (tens of thousands of files), far beyond what a Git repository is meant to
hold. It is public, so it is linked instead. A small sample of 10 image/CSV pairs is included
in `data/sample/` (CC BY 4.0 permits redistribution with attribution) so the code can be run
immediately after cloning.

## Getting the full dataset
1. Open the Zenodo record above and download the image/CSV files (check the file list on the
   record page for the exact archive names).
2. Extract them so that all images and their CSVs are in one folder, for example
   `data/full/`. That folder is listed in `.gitignore`.
3. On a machine without a browser, copy the download link from the Zenodo page and use
   `wget "<link>"` or `curl -L -O "<link>"`.

## Expected format
One folder containing pairs with the **same file name stem**:

```
<name>.jpg     micrograph
<name>.csv     one row per fiber
```

Columns used by this project:

| CSV column | Meaning | Used by |
|---|---|---|
| `a_xx`, `a_yy`, `a_zz` | analytical orientation tensor of the image (same value on every row) | `fiber_pipeline.py` (ground truth) |
| `phi`, `beta_deg` | in-plane angle and out-of-plane tilt (degrees) of each fiber | `check_gt.py` |
| `a`, `b` | full minor / major axis lengths of each fiber ellipse (px) | `check_gt.py` |
| `ellipse_area`, `intersection_area` | fiber area, and the part of it inside the image (px²) | `check_gt.py` |

Tensor convention (established with `src/check_gt.py`): `a_xx` is the **out-of-plane** share,
`a_yy` and `a_zz` are the **in-plane** shares. Fibers can extend past the image border, and the
stored tensor counts every fiber, including ones that are partly or mostly cut off.

Files in the real dataset may have unusual names (for example names that contain commas). The
code handles them as plain strings.
