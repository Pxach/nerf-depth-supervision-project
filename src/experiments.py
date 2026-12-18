"""
Experiment definitions for exp02 (Phase 2) and exp03 (Phase 3). The notebooks import these lists, and the same
runs can be launched from a terminal at the repository root (more robust for overnight sweeps):

  python src/experiments.py synth1             # Lego: baseline + lambda sweep at every view count   (16 runs)
  python src/experiments.py synth2             # Chair: baseline vs lambda* at every view count       (8 runs)
  python src/experiments.py synth3             # Lego, 5 views: sparse / noisy / outlier depth        (7 runs)
  python src/experiments.py llff1              # Fern, 3 views: depth-loss ablation                   (5 runs)
  python src/experiments.py llff2              # Fern/Flower/Horns x 3/6/9 views: baseline vs best    (18 runs)
  python src/experiments.py llff3              # Fern, 3 views: train-only vs full-model COLMAP depth  (1 run)
  python src/experiments.py synth2 --lam 0.1   # override the automatically selected lambda*
  python src/experiments.py synth1 --dry       # list the runs without training

Every run is skipped if its results.json already exists, and training saves a checkpoint every 2,000 iterations
(nerf_depth.CKPT_EVERY), so an interrupted run continues where it stopped. Just re-run the same command.
lambda* / best LLFF loss are chosen automatically from finished runs (see choose_lambda / choose_llff_loss).
"""
import argparse
import numpy as np
import nerf_depth as nd

SYNTH_VIEWS = [25, 10, 5, 3]
LAMBDAS = [0.01, 0.1, 1.0]
LLFF_SCENES = ["fern", "flower", "horns"]
LLFF_VIEWS = [3, 6, 9]
LLFF_LAM = 0.1


def _s(iters, out, eval_max, **kw):
    return nd.synthetic_config(iters=iters, out=out, eval_max=eval_max, **kw)


def _l(iters, out, eval_max, **kw):
    return nd.llff_config(iters=iters, out=out, eval_max=eval_max, **kw)


# ------------------------------------------------------------------ synthetic
def synth_tier1(iters=20000, out="results/exp02_synthetic_depth/runs", eval_max=0, views=SYNTH_VIEWS, lambdas=LAMBDAS):
    """H1/H2/H4 on Lego: baseline (lam=0) and the full lambda sweep at every view count."""
    return [_s(iters, out, eval_max, scene="lego", n_views=n, lam=l) for n in views for l in [0.0] + list(lambdas)]


def choose_lambda(out="results/exp02_synthetic_depth/runs", scene="lego", iters=20000, default=0.1):
    """lambda* = the lambda with the best mean PSNR over Lego view counts (selection uses Lego only,
    so Chair (Tier 2) is an untuned, held-out check)."""
    df = nd.collect_results(out)
    if not len(df):
        return default
    d = df[(df.scene == scene) & (df.lam > 0) & (df.depth_frac == 1) & (df.depth_noise == 0)
           & (df.depth_outliers == 0) & (df.depth_loss == "mse") & (df.iters == iters)]
    if not len(d):
        return default
    return float(d.groupby("lam").psnr.mean().idxmax())


def synth_tier2(lam_star, iters=20000, out="results/exp02_synthetic_depth/runs", eval_max=0, views=SYNTH_VIEWS):
    """Chair: baseline vs lambda* (generalisation of the Lego-selected lambda)."""
    return [_s(iters, out, eval_max, scene="chair", n_views=n, lam=l) for n in views for l in (0.0, lam_star)]


def synth_tier3(lam_star, iters=20000, out="results/exp02_synthetic_depth/runs", eval_max=0, n_views=5):
    """H3 (synthetic half): how much does depth quality matter? Lego, 5 views, lambda*.
    The dense, clean run at lambda* is already in Tier 1."""
    base = dict(scene="lego", n_views=n_views, lam=lam_star)
    runs = [dict(depth_frac=f) for f in (0.1, 0.01, 0.001)]                 # sparse (0.01 ~ SfM density)
    runs += [dict(depth_noise=s) for s in (0.05, 0.2)]                       # Gaussian noise (scene units)
    runs += [dict(depth_outliers=0.1), dict(depth_outliers=0.1, depth_loss="l1")]  # 10% gross outliers
    return [_s(iters, out, eval_max, **base, **r) for r in runs]


# ----------------------------------------------------------------------- LLFF
def llff_tier1(iters=20000, out="results/exp03_llff_colmap_depth/runs", eval_max=0, scene="fern", n_views=3, lam=LLFF_LAM):
    """Robust-loss ablation on Fern, 3 views."""
    return [_l(iters, out, eval_max, scene=scene, n_views=n_views, lam=0.0),
            _l(iters, out, eval_max, scene=scene, n_views=n_views, lam=lam, depth_loss="ks"),
            _l(iters, out, eval_max, scene=scene, n_views=n_views, lam=lam, depth_loss="l1"),
            _l(iters, out, eval_max, scene=scene, n_views=n_views, lam=lam, depth_loss="huber"),
            _l(iters, out, eval_max, scene=scene, n_views=n_views, lam=lam, depth_loss="ks", use_conf=False)]


def choose_llff_loss(out="results/exp03_llff_colmap_depth/runs", scene="fern", iters=20000, default="ks"):
    df = nd.collect_results(out)
    if not len(df):
        return default
    d = df[(df.scene == scene) & (df.lam > 0) & (df.use_conf == True) & (df.iters == iters)
           & (df.colmap_mode == "auto")]
    if not len(d):
        return default
    return str(d.sort_values("psnr").iloc[-1].depth_loss)


def llff_tier2(loss, iters=20000, out="results/exp03_llff_colmap_depth/runs", eval_max=0, scenes=LLFF_SCENES, views=LLFF_VIEWS, lam=LLFF_LAM):
    runs = []
    for s in scenes:
        for n in views:
            runs.append(_l(iters, out, eval_max, scene=s, n_views=n, lam=0.0))
            runs.append(_l(iters, out, eval_max, scene=s, n_views=n, lam=lam, depth_loss=loss))
    return runs


def llff_tier3(loss, iters=20000, out="results/exp03_llff_colmap_depth/runs", eval_max=0, scene="fern", n_views=3, lam=LLFF_LAM):
    """Depth from the full COLMAP model (optimised with all images) instead of train-only triangulation."""
    return [_l(iters, out, eval_max, scene=scene, n_views=n_views, lam=lam, depth_loss=loss,
               colmap_mode="full_model", tag="fullmodel")]


def run_all(cfgs, dry=False):
    print(f"{len(cfgs)} runs")
    for c in cfgs:
        if dry:
            print("  ", c.run_name())
        else:
            nd.run(c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tier", choices=["synth1", "synth2", "synth3", "llff1", "llff2", "llff3"])
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--lam", type=float, default=None, help="lambda* override (synth2/synth3)")
    ap.add_argument("--loss", default=None, help="LLFF loss override (llff2/llff3)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    lam = a.lam if a.lam is not None else choose_lambda(iters=a.iters)
    loss = a.loss or choose_llff_loss(iters=a.iters)
    cfgs = {"synth1": lambda: synth_tier1(a.iters),
            "synth2": lambda: synth_tier2(lam, a.iters),
            "synth3": lambda: synth_tier3(lam, a.iters),
            "llff1": lambda: llff_tier1(a.iters),
            "llff2": lambda: llff_tier2(loss, a.iters),
            "llff3": lambda: llff_tier3(loss, a.iters)}[a.tier]()
    if a.tier in ("synth2", "synth3"):
        print(f"lambda* = {lam:g}")
    if a.tier in ("llff2", "llff3"):
        print(f"LLFF depth loss = {loss}")
    run_all(cfgs, a.dry)
