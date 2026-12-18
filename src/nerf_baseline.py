"""
Phase 1: Baseline NeRF on NeRF Synthetic with few-view subsampling.

Example:
  python src/nerf_baseline.py --data_dir data/raw/nerf_synthetic --scene lego --n_views 100 --iters 200000
  python src/nerf_baseline.py --data_dir data/raw/nerf_synthetic --scene lego --n_views 5   --iters 50000

Outputs go to results/exp01_baseline/runs/<scene>_<n_views>views_seed<seed>/ :
  results.json, ckpt.pt, test_XXX_{pred,gt,depth}.png
"""
import os, json, argparse, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import imageio.v2 as imageio
from PIL import Image
from tqdm import tqdm
torch.set_float32_matmul_precision("high")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_blender(basedir, split, half_res=True, skip=1):
    with open(os.path.join(basedir, f"transforms_{split}.json")) as f:
        meta = json.load(f)
    imgs, poses = [], []
    for fr in meta["frames"][::skip]:
        im = Image.open(os.path.join(basedir, fr["file_path"] + ".png")).convert("RGBA")
        if half_res:
            im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
        imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
        poses.append(np.array(fr["transform_matrix"], dtype=np.float32))
    imgs, poses = np.stack(imgs), np.stack(poses)
    H, W = imgs.shape[1:3]
    focal = 0.5 * W / np.tan(0.5 * float(meta["camera_angle_x"]))
    imgs = imgs[..., :3] * imgs[..., 3:] + (1.0 - imgs[..., 3:])  # white background
    return imgs, poses, (H, W, float(focal))


def select_views(poses, n, seed):
    """Deterministic, well-spread subset via farthest-point sampling on camera centres.
    Same seed => subsets are nested (the 3 views are contained in the 5, etc.)."""
    if n >= len(poses):
        return np.arange(len(poses))
    pos = poses[:, :3, 3]
    rng = np.random.RandomState(seed)
    sel = [int(rng.randint(len(pos)))]
    d = np.linalg.norm(pos - pos[sel[0]], axis=1)
    while len(sel) < n:
        i = int(d.argmax())
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(pos - pos[i], axis=1))
    return np.array(sorted(sel))


def get_rays(H, W, focal, c2w):
    i, j = torch.meshgrid(
        torch.arange(W, device=c2w.device, dtype=torch.float32),
        torch.arange(H, device=c2w.device, dtype=torch.float32),
        indexing="xy",
    )
    dirs = torch.stack([(i - W * 0.5) / focal, -(j - H * 0.5) / focal, -torch.ones_like(i)], -1)
    rd = (dirs[..., None, :] * c2w[:3, :3]).sum(-1)
    ro = c2w[:3, 3].expand(rd.shape)
    return ro, rd


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class PosEnc(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(L)) * np.pi)
        self.out_dim = 3 + 6 * L

    def forward(self, x):
        xf = x[..., None] * self.freqs  # [..., 3, L]
        return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


class NeRF(nn.Module):
    def __init__(self, W=256, D=8, skip=4, Lx=10, Ld=4):
        super().__init__()
        self.skip = skip
        self.pe_x, self.pe_d = PosEnc(Lx), PosEnc(Ld)
        dx, dd = self.pe_x.out_dim, self.pe_d.out_dim
        self.layers = nn.ModuleList(
            [nn.Linear(dx, W)]
            + [nn.Linear(W + dx if i == skip + 1 else W, W) for i in range(1, D)]
        )
        self.sigma = nn.Linear(W, 1)
        self.feat = nn.Linear(W, W)
        self.rgb1 = nn.Linear(W + dd, W // 2)
        self.rgb2 = nn.Linear(W // 2, 3)

    def forward(self, pts, rd):
        shp = pts.shape[:-1]
        x = self.pe_x(pts.reshape(-1, 3))
        d = rd / rd.norm(dim=-1, keepdim=True)
        d = self.pe_d(d[:, None].expand(*shp, 3).reshape(-1, 3))
        h = x
        for i, l in enumerate(self.layers):
            h = F.relu(l(h))
            if i == self.skip:
                h = torch.cat([x, h], -1)
        sigma = self.sigma(h)
        c = self.rgb2(F.relu(self.rgb1(torch.cat([self.feat(h), d], -1))))
        return torch.cat([c, sigma], -1).reshape(*shp, 4)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def raw2outputs(raw, z, rd, noise_std=0.0):
    dists = z[..., 1:] - z[..., :-1]
    dists = torch.cat([dists, torch.full_like(dists[..., :1], 1e10)], -1)
    dists = dists * rd.norm(dim=-1, keepdim=True)
    rgb = torch.sigmoid(raw[..., :3])
    s = raw[..., 3]
    if noise_std > 0:
        s = s + torch.randn_like(s) * noise_std
    alpha = 1.0 - torch.exp(-F.relu(s) * dists)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], -1), -1)[..., :-1]
    w = alpha * T
    rgb_map = (w[..., None] * rgb).sum(-2)
    depth = (w * z).sum(-1)  # expected depth (used for depth supervision in Phase 2)
    acc = w.sum(-1)
    rgb_map = rgb_map + (1.0 - acc[..., None])  # white background
    return rgb_map, depth, acc, w


def sample_pdf(bins, weights, n, det):
    weights = weights + 1e-5
    pdf = weights / weights.sum(-1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    if det:
        u = torch.linspace(0.0, 1.0, n, device=bins.device).expand(*cdf.shape[:-1], n)
    else:
        u = torch.rand(*cdf.shape[:-1], n, device=bins.device)
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = (inds - 1).clamp(min=0)
    above = inds.clamp(max=cdf.shape[-1] - 1)
    cdf_b, cdf_a = torch.gather(cdf, -1, below), torch.gather(cdf, -1, above)
    bin_b, bin_a = torch.gather(bins, -1, below), torch.gather(bins, -1, above)
    denom = cdf_a - cdf_b
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    return bin_b + (u - cdf_b) / denom * (bin_a - bin_b)


def render_rays(coarse, fine, ro, rd, near, far, Nc, Nf, perturb):
    n = ro.shape[0]
    t = torch.linspace(0.0, 1.0, Nc, device=ro.device)
    z = (near * (1 - t) + far * t).expand(n, Nc)
    if perturb:
        mids = 0.5 * (z[:, 1:] + z[:, :-1])
        upper, lower = torch.cat([mids, z[:, -1:]], -1), torch.cat([z[:, :1], mids], -1)
        z = lower + (upper - lower) * torch.rand_like(z)
    pts = ro[:, None] + rd[:, None] * z[..., None]
    rgb_c, depth_c, acc_c, w = raw2outputs(coarse(pts, rd), z, rd)
    out = {"rgb_c": rgb_c, "depth_c": depth_c, "rgb": rgb_c, "depth": depth_c, "acc": acc_c}
    if Nf > 0:
        zm = 0.5 * (z[:, 1:] + z[:, :-1])
        zf = sample_pdf(zm, w[:, 1:-1], Nf, det=not perturb).detach()
        z2, _ = torch.sort(torch.cat([z, zf], -1), -1)
        pts = ro[:, None] + rd[:, None] * z2[..., None]
        rgb, depth, acc, _ = raw2outputs(fine(pts, rd), z2, rd)
        out.update({"rgb": rgb, "depth": depth, "acc": acc})
    return out


@torch.no_grad()
def render_image(coarse, fine, c2w, H, W, focal, near, far, Nc, Nf, chunk):
    ro, rd = get_rays(H, W, focal, c2w)
    ro, rd = ro.reshape(-1, 3), rd.reshape(-1, 3)
    rgbs, deps = [], []
    for i in range(0, ro.shape[0], chunk):
        o = render_rays(coarse, fine, ro[i:i + chunk], rd[i:i + chunk], near, far, Nc, Nf, perturb=False)
        rgbs.append(o["rgb"]); deps.append(o["depth"])
    return torch.cat(rgbs).reshape(H, W, 3).clamp(0, 1), torch.cat(deps).reshape(H, W)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate(coarse, fine, timgs, tposes, H, W, focal, a, dev, outdir):
    from skimage.metrics import structural_similarity
    import lpips
    lp = lpips.LPIPS(net="vgg").to(dev).eval()
    coarse.eval(); fine.eval()
    per = []
    for k in tqdm(range(len(tposes)), desc="eval"):
        pred, depth = render_image(coarse, fine, torch.tensor(tposes[k], device=dev), H, W, focal,
                                   a.near, a.far, a.N_samples, a.N_importance, a.chunk)
        pred_np, gt = pred.cpu().numpy(), timgs[k]
        psnr = float(-10.0 * np.log10(np.mean((pred_np - gt) ** 2)))
        ssim = float(structural_similarity(pred_np, gt, channel_axis=2, data_range=1.0))
        with torch.no_grad():
            to_t = lambda x: torch.tensor(x, device=dev).permute(2, 0, 1)[None] * 2 - 1
            lpv = float(lp(to_t(pred_np), to_t(gt)).item())
        per.append({"idx": k, "psnr": psnr, "ssim": ssim, "lpips": lpv})
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_pred.png"), (pred_np * 255).astype(np.uint8))
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_gt.png"), (gt * 255).astype(np.uint8))
        d = depth.cpu().numpy()
        d = np.clip((d - a.near) / (a.far - a.near), 0, 1)
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_depth.png"), (d * 255).astype(np.uint8))
    return per


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/raw/nerf_synthetic")
    p.add_argument("--scene", default="lego")
    p.add_argument("--n_views", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=50000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--N_samples", type=int, default=64)
    p.add_argument("--N_importance", type=int, default=128)
    p.add_argument("--chunk", type=int, default=2048, help="rays per forward pass at eval; lower if OOM")
    p.add_argument("--near", type=float, default=2.0)
    p.add_argument("--far", type=float, default=6.0)
    p.add_argument("--precrop_iters", type=int, default=500)
    p.add_argument("--precrop_frac", type=float, default=0.5)
    p.add_argument("--test_skip", type=int, default=8, help="use every k-th test image (200 -> 25)")
    p.add_argument("--full_res", action="store_true", help="800x800 instead of 400x400")
    p.add_argument("--out", default="results/exp01_baseline/runs")
    return p.parse_args()


def main():
    a = parse()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    half = not a.full_res
    base = os.path.join(a.data_dir, a.scene)
    outdir = os.path.join(a.out, f"{a.scene}_{a.n_views}views_seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)

    imgs, poses, (H, W, focal) = load_blender(base, "train", half)
    sel = select_views(poses, a.n_views, a.seed)
    print(f"Selected train views ({len(sel)}): {sel.tolist()}")
    imgs, poses = imgs[sel], poses[sel]
    timgs, tposes, _ = load_blender(base, "test", half, skip=a.test_skip)

    rays = torch.stack([torch.stack(get_rays(H, W, focal, torch.tensor(p, device=dev)), 0) for p in poses], 0)  # [N,2,H,W,3]
    rgb_all = torch.tensor(imgs, device=dev)
    N = len(sel)

    coarse, fine = NeRF().to(dev), NeRF().to(dev)
    opt = torch.optim.Adam(list(coarse.parameters()) + list(fine.parameters()), lr=a.lr)

    t0 = time.time()
    pbar = tqdm(range(1, a.iters + 1), desc="train")
    for it in pbar:
        coarse.train(); fine.train()
        if it <= a.precrop_iters:
            dh, dw = int(H // 2 * a.precrop_frac), int(W // 2 * a.precrop_frac)
            ys = torch.randint(H // 2 - dh, H // 2 + dh, (a.batch,), device=dev)
            xs = torch.randint(W // 2 - dw, W // 2 + dw, (a.batch,), device=dev)
        else:
            ys = torch.randint(0, H, (a.batch,), device=dev)
            xs = torch.randint(0, W, (a.batch,), device=dev)
        vi = torch.randint(0, N, (a.batch,), device=dev)
        ro, rd, tgt = rays[vi, 0, ys, xs], rays[vi, 1, ys, xs], rgb_all[vi, ys, xs]

        out = render_rays(coarse, fine, ro, rd, a.near, a.far, a.N_samples, a.N_importance, perturb=True)
        loss_f = F.mse_loss(out["rgb"], tgt)
        loss = loss_f + F.mse_loss(out["rgb_c"], tgt)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.1 ** (it / a.iters))

        if it % 200 == 0:
            psnr = -10.0 * torch.log10(loss_f.detach())
            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{psnr.item():.2f}")

    train_time = time.time() - t0
    torch.save({"coarse": coarse.state_dict(), "fine": fine.state_dict(), "args": vars(a)},
               os.path.join(outdir, "ckpt.pt"))

    per = evaluate(coarse, fine, timgs, tposes, H, W, focal, a, dev, outdir)
    summary = {k: float(np.mean([p[k] for p in per])) for k in ("psnr", "ssim", "lpips")}
    res = {"scene": a.scene, "n_views": a.n_views, "seed": a.seed, "iters": a.iters,
           "train_views": sel.tolist(), "train_time_s": train_time, "mean": summary, "per_image": per}
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n{a.scene} | {a.n_views} views | PSNR {summary['psnr']:.2f} | "
          f"SSIM {summary['ssim']:.3f} | LPIPS {summary['lpips']:.3f}")


if __name__ == "__main__":
    main()
