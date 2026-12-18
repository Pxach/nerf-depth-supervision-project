# exp01_baseline: baseline NeRF on NeRF Synthetic

**Paper:** Sections III-A1 and IV-A; Table III. **Notebook:** `notebooks/exp01_baseline.ipynb`. **Code:** `src/nerf_baseline.py`, launched by `src/run_baselines.py`.

A standard NeRF was trained for 20,000 iterations at 400 × 400 on the original train split, with nested view subsets chosen by farthest-point sampling (seed 0). Evaluation uses 25 test images (every 8th frame).

## runs/

Nine runs, named `<scene>_<N>views_seed0`:
- Lego: 100, 25, 10, 5 and 3 views.
- Chair: 25, 10, 5 and 3 views.

| File | Content | In Git |
|---|---|---|
| `results.json` | scene, view count, seed, iterations, selected training views, PSNR / SSIM / LPIPS for every test view and on average, training time | yes |
| `test_000_{pred,gt,depth}.png` | example prediction, ground truth and rendered depth for the first test view | yes |
| `test_XXX_*.png` (other views) | predictions for the remaining 24 test views | no (local only) |
| `ckpt.pt` | trained coarse and fine networks | no (local only) |

`runs/summary.csv` is the table written by `src/summarize.py`.

## dev_runs/

Development checks, not reported in the paper:
- `debug/`: a 2,000-iteration smoke test.
- `timing/`: a 500-iteration speed test.

## figures/

These two figures were made from `runs/` for the written report; the notebook does not save them.
- `report_phase1_baseline_metrics.png`: PSNR, SSIM and LPIPS against the number of views.
- `report_phase1_baseline_renders.png`: the same test view rendered with each view count.
