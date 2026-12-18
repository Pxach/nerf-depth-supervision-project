# exp04_evaluation_analysis: hypothesis tests and analysis

**Paper:** Sections III-E and IV-A to IV-F; Fig. 4. The numbers in Tables III–VII come from these tables and from the run folders of exp01–exp03.
**Notebook:** `notebooks/exp04_evaluation_analysis.ipynb`.

No model is trained here. The notebook combines the results of exp01–exp03, tests hypotheses H1–H4 with fixed decision rules, runs paired Wilcoxon tests over the evaluation views, and studies failure cases.

## tables/

Each table is available as CSV and as LaTeX (`.tex`), except `hypothesis_summary`, which is CSV only.

| File | Content |
|---|---|
| `synthetic_all_runs` | every exp02 run with all image and geometry metrics |
| `synthetic_baseline_vs_depth` | exp02, baseline vs. λ* = 0.01 |
| `llff_all_runs` | every exp03 run |
| `llff_baseline_vs_depth` | exp03, baseline vs. KL |
| `hypothesis_summary.csv` | H1–H4: evidence, decision rule and verdict |

## figures/

| File | Content |
|---|---|
| `h1_image_quality.png` | H1: PSNR, SSIM and LPIPS, baseline vs. depth (synthetic) |
| `h2_geometry.png` | H2: depth MAE, accuracy, completeness and Chamfer distance |
| `h2_psnr_vs_chamfer.png` | rendering quality against geometry for every synthetic run |
| `h3_synthetic_ablation.png` | H3: gain for each depth-quality variant |
| `h3_cross_dataset_gain.png` | H3: gain against views, synthetic vs. LLFF |
| `h4_lambda.png` | H4: metrics against λ for each view count |
| `failure_per_view_gain.png` | PSNR gain for each evaluation view |
| `failure_best_worst_lego_3v.png` | Lego, 3 views: best and worst evaluation view |
| `failure_point_clouds_lego_3v.png` | Lego, 3 views: point clouds (paper Fig. 4) |
