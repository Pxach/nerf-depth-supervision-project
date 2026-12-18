# Improving 3D Scene Reconstruction from Limited Views Using NeRF and Depth Supervision

Ghita Sbai, School of Science and Engineering, Al Akhawayn University in Ifrane, Fall 2026.

This project measures how much depth supervision improves novel view synthesis and reconstruction quality as the number of training views decreases. A NeRF baseline implemented in PyTorch is extended with four depth losses (MSE, L1, Huber and the KL loss of DS-NeRF) and evaluated on NeRF Synthetic (Lego, Chair) with clean depth and on LLFF (Fern, Flower, Horns) with sparse COLMAP depth. The paper is [documentation/paper/final_paper.pdf](documentation/paper/final_paper.pdf).

## Experiments

The experiment prefixes follow the order of the paper.

| Experiment | Paper | Data | Prompts | Notebook | Results |
|---|---|---|---|---|---|
| `exp01_baseline` | Sec. III-A1, IV-A; Table III | NeRF Synthetic, Lego and Chair, train split | none | [exp01_baseline.ipynb](notebooks/exp01_baseline.ipynb) | [results/exp01_baseline/](results/exp01_baseline/) |
| `exp02_synthetic_depth` | Sec. III-A1, III-D, IV-B to IV-D; Tables IV to VI; Figs. 1, 2 | NeRF Synthetic, Lego and Chair, test split with ground truth depth | none | [exp02_synthetic_depth.ipynb](notebooks/exp02_synthetic_depth.ipynb) | [results/exp02_synthetic_depth/](results/exp02_synthetic_depth/) |
| `exp03_llff_colmap_depth` | Sec. III-A2, III-D, IV-D, IV-E; Tables II, VII; Fig. 3 | LLFF, Fern, Flower and Horns with the COLMAP database | none | [exp03_llff_colmap_depth.ipynb](notebooks/exp03_llff_colmap_depth.ipynb) | [results/exp03_llff_colmap_depth/](results/exp03_llff_colmap_depth/) |
| `exp04_evaluation_analysis` | Sec. III-E, IV-A to IV-F; Fig. 4 | results of exp01 to exp03 | none | [exp04_evaluation_analysis.ipynb](notebooks/exp04_evaluation_analysis.ipynb) | [results/exp04_evaluation_analysis/](results/exp04_evaluation_analysis/) |

## Repository structure

```
data/
  raw/              NeRF Synthetic and LLFF datasets (not in Git, download links in data/README.md)
  processed/        no stored files, preprocessing runs at load time in src/
prompts/            no prompt templates, as no experiment uses a language model
notebooks/          exp01 to exp04, in paper order
src/
  nerf_baseline.py  NeRF model, rendering, view selection and exp01 training
  nerf_depth.py     depth data, depth losses, COLMAP triangulation, metrics and training loop
  experiments.py    run lists for exp02 and exp03
  plotting.py       plotting helpers
  run_baselines.py  launcher for the exp01 runs
  summarize.py      exp01 summary table
results/
  exp01_baseline/             runs/ (metrics as JSON, example renders), figures/
  exp02_synthetic_depth/      runs/ (metrics and training logs as JSON, example renders), figures/
  exp03_llff_colmap_depth/    runs/ (same layout as exp02), figures/
  exp04_evaluation_analysis/  tables/ (CSV and LaTeX), figures/
documentation/
  paper/            final paper (Word and PDF), progress report (PDF and LaTeX source zip)
  presentation/     progress and final presentations (PowerPoint)
```

Each results folder has a README describing its files. Model checkpoints, rendered depth maps, point clouds and most per view renders are kept out of Git because of their size.

## Setup

The code requires Python 3.12 and an NVIDIA GPU with CUDA 11.8. All runs used an RTX 3070 Laptop GPU. The dependencies are listed in `requirements.txt`:

```
pip install -r requirements.txt
```

The notebooks run in order from exp01 to exp04, from the repository root or from `notebooks/`. A run is skipped when its `results.json` already exists, so running a notebook again does not retrain the models.
