# Data

The datasets are not stored in Git because of their size (about 0.8 GB for the five scenes used). The code expects them under `data/raw/`:

```
data/raw/
├── nerf_synthetic/
│   ├── lego/    train/, val/, test/ (test images with depth maps), transforms_*.json
│   └── chair/
└── nerf_llff_data/
    ├── fern/    images_8/, poses_bounds.npy, sparse/0/, database.db
    ├── flower/
    └── horns/
```

## NeRF Synthetic (exp01, exp02)

- **Source:** official NeRF release (Mildenhall et al., ECCV 2020), linked from https://github.com/bmild/nerf.
- **Access:** the zip is expected at `data/raw/archive.zip`. The third code cell of `notebooks/exp01_baseline.ipynb` extracts it into `data/raw/nerf_synthetic/`.
- **Scenes used:** `lego` and `chair`. Depth maps exist only in the test split.

## LLFF (exp03)

- **Source:** Hugging Face mirror of the official LLFF release, https://huggingface.co/datasets/YouLiXiya/nerf/resolve/main/nerf_llff_data.zip (about 1.8 GB).
- **Access:** the third code cell of `notebooks/exp03_llff_colmap_depth.ipynb` downloads the zip and extracts `fern`, `flower` and `horns` into `data/raw/nerf_llff_data/`.

## Processed data

No processed dataset is stored. Preprocessing runs at load time and is described in [processed/README.md](processed/README.md).
