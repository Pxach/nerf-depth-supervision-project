"""exp01: train the nine baseline NeRF runs (Lego: 100/25/10/5/3 views, Chair: 25/10/5/3 views).
Run from the repository root: python src/run_baselines.py   (finished runs are skipped)."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "raw", "nerf_synthetic")
OUT = os.path.join(ROOT, "results", "exp01_baseline", "runs")

ITERS = 20000
RUNS = [("lego", n) for n in [100, 25, 10, 5, 3]] + [("chair", n) for n in [25, 10, 5, 3]]

for scene, n in RUNS:
    if os.path.exists(os.path.join(OUT, f"{scene}_{n}views_seed0", "results.json")):
        print(f"skip {scene} {n}")
        continue
    subprocess.run([sys.executable, os.path.join(HERE, "nerf_baseline.py"), "--data_dir", DATA, "--out", OUT,
                    "--scene", scene, "--n_views", str(n), "--iters", str(ITERS), "--seed", "0",
                    "--test_skip", "8"], check=True)
