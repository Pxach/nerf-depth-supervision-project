# exp02_synthetic_depth: depth supervision with clean ground-truth depth (NeRF Synthetic)

**Paper:** Sections III-A1, III-D and IV-B to IV-D; Tables IV–VI; Figs. 1–2.
**Notebook:** `notebooks/exp02_synthetic_depth.ipynb`.
**Code:** `src/nerf_depth.py`; run lists in `src/experiments.py` (tiers `synth1` to `synth3`).

**Protocol:** training views come from the even test frames, and evaluation uses the 25 odd frames 1, 9, …, 193. The baselines (`*_base`) were re-trained under this protocol, so every comparison uses identical views. The depth loss is MSE.

## runs/ (31 runs)

| Tier | Runs | Folder names |
|---|---|---|
| λ sweep, Lego, 25 / 10 / 5 / 3 views, λ ∈ {0, 0.01, 0.1, 1} | 16 | `lego_<N>v_seed0_base`, `lego_<N>v_seed0_mse_lam<λ>` |
| Chair, baseline vs. λ* = 0.01 | 8 | `chair_<N>v_seed0_base`, `chair_<N>v_seed0_mse_lam0.01` |
| Depth-quality ablation, Lego, 5 views, λ* = 0.01 | 7 | `..._frac{0.1,0.01,0.001}` (sparse), `..._noise{0.05,0.2}` (Gaussian noise), `..._outl0.1` (10 % outliers, MSE and L1) |

| File | Content | In Git |
|---|---|---|
| `results.json` | full configuration, training and evaluation views, depth-set statistics, and metrics for every view and on average (PSNR, SSIM, LPIPS, depth MAE / RMSE / AbsRel, Chamfer, accuracy, completeness, F-score) | yes |
| `history.json` | training loss, depth loss and training PSNR every 100 iterations | yes |
| `test_000_{pred,gt,depth}.png` | example prediction for the first evaluation view | yes |
| other `test_XXX_*.png`, `ckpt.pt`, `eval_maps.npz` (rendered depth maps), `pred_points.ply` / `gt_points.ply` (point clouds) | large files | no (local only) |

## figures/

| File | Content |
|---|---|
| `phase2_depth_calibration.png` | calibration of the depth-PNG encoding (paper Fig. 1) |
| `phase2_qualitative_lego.png` | Lego, 3 and 5 views: renders and depth maps (paper Fig. 2) |
| `phase2_protocol_cameras.png` | camera layout of the depth protocol |
| `phase2_depth_inputs.png` | dense, sparse and noisy depth inputs of the ablation |
| `phase2_lego_lambda_sweep.png` | Lego metrics against λ |
| `phase2_chair_baseline_vs_depth.png` | Chair, baseline vs. depth supervision |
