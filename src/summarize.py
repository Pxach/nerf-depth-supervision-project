"""Collect all results/exp01_baseline/runs/*/results.json into one table (printed + saved to results/exp01_baseline/runs/summary.csv).
Run from the repository root: python src/summarize.py"""
import glob, json, os, sys
from collections import defaultdict

out_dir = sys.argv[1] if len(sys.argv) > 1 else "results/exp01_baseline/runs"
rows = []
for f in glob.glob(os.path.join(out_dir, "*", "results.json")):
    r = json.load(open(f))
    rows.append((r["scene"], r["n_views"], r["seed"], r["iters"],
                 r["mean"]["psnr"], r["mean"]["ssim"], r["mean"]["lpips"], r["train_time_s"] / 60))
rows.sort(key=lambda x: (x[0], -x[1], x[2]))

header = "scene,n_views,seed,iters,psnr,ssim,lpips,train_min"
lines = [header] + [f"{s},{n},{sd},{it},{p:.3f},{ss:.4f},{l:.4f},{t:.1f}" for s, n, sd, it, p, ss, l, t in rows]
open(os.path.join(out_dir, "summary.csv"), "w").write("\n".join(lines))

print(f"{'scene':<8}{'views':>6}{'seed':>5}{'iters':>8}{'PSNR':>8}{'SSIM':>8}{'LPIPS':>8}{'min':>7}")
for s, n, sd, it, p, ss, l, t in rows:
    print(f"{s:<8}{n:>6}{sd:>5}{it:>8}{p:>8.2f}{ss:>8.3f}{l:>8.3f}{t:>7.1f}")
