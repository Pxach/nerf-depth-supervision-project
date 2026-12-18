# exp03_llff_colmap_depth: depth supervision with sparse COLMAP depth (LLFF)

**Paper:** Sections III-A2, III-D, IV-D and IV-E; Tables II and VII; Fig. 3.
**Notebook:** `notebooks/exp03_llff_colmap_depth.ipynb`.
**Code:** `src/nerf_depth.py`; run lists in `src/experiments.py` (tiers `llff1` to `llff3`).

**Protocol:**
- Images are 504 × 378 and rays use NDC.
- Every 8th image is held out for testing.
- 3, 6 or 9 training views are spread evenly over the remaining images.
- Sparse depth is triangulated from matches between training images only.
- All depth runs use λ = 0.1.

## runs/ (22 runs)

| Tier | Runs | Folder names |
|---|---|---|
| Depth-loss study, Fern, 3 views | 5 | `fern_3v_seed0_base`, `..._ks_lam0.1` (KL), `..._l1_lam0.1`, `..._huber_lam0.1`, `..._ks_lam0.1_noconf` (KL without confidence weights) |
| Baseline vs. KL, Fern / Flower / Horns at 3 / 6 / 9 views | 18 (2 shared with the loss study) | `<scene>_<N>v_seed0_base`, `<scene>_<N>v_seed0_ks_lam0.1` |
| Control: depth from the full (all-image) COLMAP model | 1 | `fern_3v_seed0_ks_lam0.1_fullmodel` |

| File | Content | In Git |
|---|---|---|
| `results.json` | configuration, training and test views, sparse-depth statistics, PSNR / SSIM / LPIPS for every view and on average, held-out COLMAP depth error (AbsRel) | yes |
| `history.json` | training log every 100 iterations | yes |
| `test_000_{pred,gt,disp}.png` | example prediction, ground truth and disparity for the first test view | yes |
| other `test_XXX_*.png`, `ckpt.pt`, `eval_maps.npz` | large files | no (local only) |

## figures/

| File | Content |
|---|---|
| `phase3_qualitative.png` | test views with 3 training views: renders and disparity (paper Fig. 3) |
| `phase3_llff_baseline_vs_depth.png` | PSNR and held-out AbsRel against the number of views |
| `phase3_fern_conventions.png` | check that the COLMAP and NeRF coordinate frames agree |
| `phase3_fern_sparse_depth.png` | sparse depth points for Fern, 3 views |
| `phase3_sparse_depth_stats.csv` | sparse-depth statistics for each scene and view count (paper Table II) |
