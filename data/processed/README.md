# Processed data

No processed dataset is saved to disk. Every preprocessing step runs when a dataset is loaded, in `src/nerf_baseline.py` and `src/nerf_depth.py`, so all runs read the raw files in `data/raw/`.

## NeRF Synthetic (exp01, exp02)

- **Images:** downsampled from 800 × 800 to 400 × 400, and RGBA images composited onto a white background.
- **Depth targets** (`load_synthetic_depth`):
  - The 8-bit PNG value *v* is decoded as the Euclidean distance `8·(1 − v/255)`.
  - That distance is divided by the ray-direction norm to give the planar NeRF ray depth.
  - The object mask is eroded by 1 pixel to drop anti-aliased edge pixels.
- **Depth-quality variants for the exp02 ablation** (`build_synthetic_depth_set`): random subsampling to 10 %, 1 % or 0.1 % of the pixels, Gaussian noise, or 10 % outliers.

## LLFF (exp03)

- **Images:** the 8× downsampled images (504 × 378).
- **Poses:** recentered, with rays converted to normalized device coordinates (NDC).
- **Sparse depth** (`triangulate_training_points`):
  - Triangulated from COLMAP feature matches between training images only.
  - A point is kept only if its reprojection error is ≤ 2 px and its triangulation angle is ≥ 1°.
  - Each point gets a confidence weight from its reprojection error.

Statistics of the sparse depth for each scene and view count are in `results/exp03_llff_colmap_depth/figures/phase3_sparse_depth_stats.csv` (Table II of the paper).
