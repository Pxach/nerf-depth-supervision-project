"""
nerf_depth.py - shared code for Phases 2-4 (depth-supervised NeRF).

The model, positional encoding, hierarchical sampler, ray generator and view
selection are imported unchanged from Phase 1 (nerf_baseline.py), so every
run here uses exactly the same architecture as the baseline.

This module adds:
  * NeRF Synthetic ground-truth depth (test split only; calibrated encoding)
  * LLFF loading (poses_bounds.npy, recentering, NDC rays)
  * COLMAP readers + sparse depth triangulated from the *training views only*
  * depth losses: mse | l1 | huber (smooth-L1) | ks (DS-NeRF ray-distribution loss)
  * geometry metrics: depth MAE/RMSE/AbsRel, Chamfer, accuracy, completeness, F-score
  * run(cfg): resumable train + evaluate, writing <out>/<run_name>/results.json

Loss:  L = L_rgb(coarse) + L_rgb(fine) + lam * [L_depth(fine) + L_depth(coarse)]
"""
import os, json, glob, time, math, sqlite3, struct, gc
from dataclasses import dataclass, asdict, fields

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import imageio.v2 as imageio
from tqdm.auto import tqdm

from nerf_baseline import NeRF, sample_pdf, get_rays, select_views

torch.set_float32_matmul_precision("high")

# Depth PNGs in NeRF Synthetic: 8-bit, background = 0,
# euclidean camera distance = DEPTH_SCALE * (1 - v / 255).
# (Calibrated against the Phase-1 Lego-100 model in notebook 02.)
DEPTH_SCALE = 8.0


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Config:
    dataset: str = "synthetic"        # "synthetic" | "llff"
    data_dir: str = "data/raw/nerf_synthetic"
    scene: str = "lego"
    n_views: int = 5
    seed: int = 0
    iters: int = 20000
    batch: int = 1024
    lr: float = 5e-4
    N_samples: int = 64
    N_importance: int = 128
    chunk: int = 2048
    near: float = 2.0
    far: float = 6.0
    precrop_iters: int = 500
    precrop_frac: float = 0.5
    white_bkgd: bool = True
    raw_noise_std: float = 0.0
    # --- depth supervision ---
    lam: float = 0.0                  # 0 => baseline (no depth rays are rendered at all)
    depth_loss: str = "mse"           # mse | l1 | huber | ks
    depth_batch: int = 256            # extra rays per step drawn from the depth set
    depth_on_coarse: bool = True
    huber_delta: float = 0.05         # smooth-L1 transition (depth units)
    ks_sigma: float = 0.05            # std of the target ray distribution for 'ks'
    # synthetic ablations
    depth_frac: float = 1.0           # keep this fraction of valid depth pixels (sparse depth)
    depth_noise: float = 0.0          # additive Gaussian noise std (scene units)
    depth_outliers: float = 0.0       # fraction of depth targets replaced by U[near, far]
    # LLFF
    factor: int = 8
    llffhold: int = 8
    colmap_mode: str = "auto"         # auto | triangulate | full_model
    use_conf: bool = True             # weight depth rays by reprojection-error confidence
    max_reproj: float = 2.0           # px, triangulation filter
    min_tri_angle: float = 1.0        # deg, triangulation filter
    # evaluation
    eval_max: int = 0                 # 0 => all evaluation views
    fscore_tau: float = 0.05          # distance threshold for precision/recall (scene units)
    voxel: float = 0.01               # voxel size for point-cloud downsampling
    out: str = "results/exp02_synthetic_depth/runs"
    tag: str = ""

    def run_name(self):
        s = f"{self.scene}_{self.n_views}v_seed{self.seed}_"
        s += "base" if self.lam == 0 else f"{self.depth_loss}_lam{self.lam:g}"
        if self.lam > 0:
            if self.depth_frac < 1: s += f"_frac{self.depth_frac:g}"
            if self.depth_noise > 0: s += f"_noise{self.depth_noise:g}"
            if self.depth_outliers > 0: s += f"_outl{self.depth_outliers:g}"
            if self.dataset == "llff" and not self.use_conf: s += "_noconf"
        if self.iters != 20000: s += f"_it{self.iters}"
        if self.tag: s += f"_{self.tag}"
        return s

    def outdir(self):
        return os.path.join(self.out, self.run_name())


def synthetic_config(**kw):
    return Config(**kw)


def llff_config(**kw):
    base = dict(dataset="llff", data_dir="data/raw/nerf_llff_data", scene="fern", n_views=3,
                near=0.0, far=1.0, white_bkgd=False, raw_noise_std=1.0, precrop_iters=0,
                depth_loss="ks", huber_delta=0.01, ks_sigma=0.02, out="results/exp03_llff_colmap_depth/runs")
    base.update(kw)
    return Config(**base)


# =============================================================================
# Rendering (same maths as nerf_baseline, plus NDC / background / weights)
# =============================================================================
def ndc_rays(H, W, focal, near, ro, rd):
    """Official NeRF NDC conversion for forward-facing scenes."""
    t = -(near + ro[..., 2]) / rd[..., 2]
    ro = ro + t[..., None] * rd
    o0 = -1.0 / (W / (2.0 * focal)) * ro[..., 0] / ro[..., 2]
    o1 = -1.0 / (H / (2.0 * focal)) * ro[..., 1] / ro[..., 2]
    o2 = 1.0 + 2.0 * near / ro[..., 2]
    d0 = -1.0 / (W / (2.0 * focal)) * (rd[..., 0] / rd[..., 2] - ro[..., 0] / ro[..., 2])
    d1 = -1.0 / (H / (2.0 * focal)) * (rd[..., 1] / rd[..., 2] - ro[..., 1] / ro[..., 2])
    d2 = -2.0 * near / ro[..., 2]
    return torch.stack([o0, o1, o2], -1), torch.stack([d0, d1, d2], -1)


def raw2outputs(raw, z, rd, white_bkgd=True, noise_std=0.0):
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
    depth = (w * z).sum(-1)          # expected depth along the ray (planar z / NDC t)
    acc = w.sum(-1)
    if white_bkgd:
        rgb_map = rgb_map + (1.0 - acc[..., None])
    return rgb_map, depth, acc, w


def render_rays(coarse, fine, ro, rd, near, far, Nc, Nf, perturb,
                white_bkgd=True, noise_std=0.0, ndc_hwf=None):
    viewdirs = rd                     # view direction always taken from world-space rays
    if ndc_hwf is not None:
        ro, rd = ndc_rays(*ndc_hwf, 1.0, ro, rd)
    n = ro.shape[0]
    t = torch.linspace(0.0, 1.0, Nc, device=ro.device)
    z = (near * (1 - t) + far * t).expand(n, Nc).contiguous()
    if perturb:
        mids = 0.5 * (z[:, 1:] + z[:, :-1])
        upper, lower = torch.cat([mids, z[:, -1:]], -1), torch.cat([z[:, :1], mids], -1)
        z = lower + (upper - lower) * torch.rand_like(z)
    pts = ro[:, None] + rd[:, None] * z[..., None]
    rgb_c, depth_c, acc_c, w_c = raw2outputs(coarse(pts, viewdirs), z, rd, white_bkgd, noise_std)
    out = {"rgb_c": rgb_c, "depth_c": depth_c, "acc_c": acc_c, "w_c": w_c, "z_c": z,
           "rgb": rgb_c, "depth": depth_c, "acc": acc_c, "w": w_c, "z": z}
    if Nf > 0:
        zm = 0.5 * (z[:, 1:] + z[:, :-1])
        zf = sample_pdf(zm, w_c[:, 1:-1], Nf, det=not perturb).detach()
        z2, _ = torch.sort(torch.cat([z, zf], -1), -1)
        pts = ro[:, None] + rd[:, None] * z2[..., None]
        rgb, depth, acc, w = raw2outputs(fine(pts, viewdirs), z2, rd, white_bkgd, noise_std)
        out.update({"rgb": rgb, "depth": depth, "acc": acc, "w": w, "z": z2})
    return out


@torch.no_grad()
def render_rays_chunked(coarse, fine, ro, rd, cfg, ndc_hwf=None):
    keys = ("rgb", "depth", "acc")
    res = {k: [] for k in keys}
    for i in range(0, ro.shape[0], cfg.chunk):
        o = render_rays(coarse, fine, ro[i:i + cfg.chunk], rd[i:i + cfg.chunk], cfg.near, cfg.far,
                        cfg.N_samples, cfg.N_importance, perturb=False,
                        white_bkgd=cfg.white_bkgd, noise_std=0.0, ndc_hwf=ndc_hwf)
        for k in keys:
            res[k].append(o[k])
    return {k: torch.cat(v) for k, v in res.items()}


@torch.no_grad()
def render_image(coarse, fine, c2w, H, W, focal, cfg, ndc_hwf=None):
    ro, rd = get_rays(H, W, focal, c2w)
    o = render_rays_chunked(coarse, fine, ro.reshape(-1, 3), rd.reshape(-1, 3), cfg, ndc_hwf)
    return (o["rgb"].reshape(H, W, 3).clamp(0, 1), o["depth"].reshape(H, W), o["acc"].reshape(H, W))


# =============================================================================
# Depth losses
# =============================================================================
def depth_loss(kind, depth, w, z, target, weight, sigma, delta):
    if kind == "mse":
        l = (depth - target) ** 2
    elif kind == "l1":
        l = (depth - target).abs()
    elif kind == "huber":             # smooth-L1: quadratic below delta, slope 1 above
        l = F.smooth_l1_loss(depth, target, reduction="none", beta=delta)
    elif kind == "ks":                # DS-NeRF: push the ray-termination distribution to N(target, sigma^2)
        dists = z[..., 1:] - z[..., :-1]
        dists = torch.cat([dists, dists[..., -1:]], -1)
        g = torch.exp(-(z - target[:, None]) ** 2 / (2 * sigma[:, None] ** 2))
        l = (-torch.log(w + 1e-5) * g * dists).sum(-1)
    else:
        raise ValueError(kind)
    return (l * weight).sum() / weight.sum().clamp_min(1e-8)


# =============================================================================
# NeRF Synthetic with ground-truth depth
# =============================================================================
def _load_rgb(path, half):
    im = Image.open(path).convert("RGBA")
    if half:
        im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return a[..., :3] * a[..., 3:] + (1.0 - a[..., 3:])   # white background (as in Phase 1)


def ray_norm_grid(H, W, focal):
    i, j = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    return np.sqrt(((i - W * 0.5) / focal) ** 2 + ((j - H * 0.5) / focal) ** 2 + 1.0)


def load_synthetic_depth(path_noext, focal_half, half=True, erode=True):
    """Returns planar z-depth (matching NeRF's expected depth) and a validity mask.

    The PNG stores euclidean distance d = 8 (1 - v/255) with v = 0 for background.
    Edge pixels are anti-aliased (mixed with background), so the mask is eroded by 1 px.
    Half resolution takes every 2nd pixel, which matches get_rays() exactly."""
    from scipy.ndimage import binary_erosion
    f = glob.glob(path_noext + "_depth_*.png")
    if not f:
        raise FileNotFoundError(path_noext + "_depth_*.png")
    v = np.asarray(Image.open(f[0]))[..., 0].astype(np.float32)
    valid = v > 0
    if erode:
        valid = binary_erosion(valid, structure=np.ones((3, 3), bool))
    dist = DEPTH_SCALE * (1.0 - v / 255.0)
    if half:
        dist, valid = dist[::2, ::2], valid[::2, ::2]
    H, W = dist.shape
    z = dist / ray_norm_grid(H, W, focal_half)
    z[~valid] = 0.0
    return z.astype(np.float32), valid


def synthetic_split(n_frames=200):
    """Protocol for depth experiments (train split has no depth maps):
    pool = even test frames (training views are chosen from these),
    eval = every 8th odd test frame (25 views, disjoint from the pool)."""
    return np.arange(0, n_frames, 2), np.arange(1, n_frames, 8)


def prepare_synthetic(cfg):
    base = os.path.join(cfg.data_dir, cfg.scene)
    meta = json.load(open(os.path.join(base, "transforms_test.json")))
    frames = meta["frames"]
    poses = np.array([fr["transform_matrix"] for fr in frames], dtype=np.float32)
    pool, ev = synthetic_split(len(frames))
    train_idx = pool[select_views(poses[pool], cfg.n_views, cfg.seed)]
    if cfg.eval_max:
        ev = ev[:cfg.eval_max]
    H = W = 400
    focal = 0.5 * W / np.tan(0.5 * float(meta["camera_angle_x"]))

    def load(idx):
        imgs, deps, masks = [], [], []
        for k in idx:
            p = os.path.join(base, frames[k]["file_path"])
            imgs.append(_load_rgb(p + ".png", True))
            d, m = load_synthetic_depth(p, focal, True)
            deps.append(d); masks.append(m)
        return np.stack(imgs), np.stack(deps), np.stack(masks)

    ti, td, tm = load(train_idx)
    ei, ed, em = load(ev)
    return dict(hwf=(H, W, float(focal)), ndc_hwf=None,
                train_idx=train_idx, train_imgs=ti, train_poses=poses[train_idx],
                train_depth=td, train_mask=tm,
                eval_idx=ev, eval_imgs=ei, eval_poses=poses[ev], eval_depth=ed, eval_mask=em)


def build_synthetic_depth_set(cfg, data):
    """All valid GT-depth pixels of the training views, optionally sparsified / corrupted."""
    rng = np.random.RandomState(cfg.seed + 1234)
    H, W, focal = data["hwf"]
    ros, rds, ts = [], [], []
    for k in range(len(data["train_idx"])):
        ys, xs = np.nonzero(data["train_mask"][k])
        if cfg.depth_frac < 1.0:
            keep = rng.rand(len(ys)) < cfg.depth_frac
            ys, xs = ys[keep], xs[keep]
        ro, rd = get_rays(H, W, focal, torch.tensor(data["train_poses"][k]))
        ros.append(ro.numpy()[ys, xs]); rds.append(rd.numpy()[ys, xs])
        ts.append(data["train_depth"][k][ys, xs])
    t = np.concatenate(ts).astype(np.float32)
    clean = t.copy()
    if cfg.depth_noise > 0:
        t = t + rng.randn(len(t)).astype(np.float32) * cfg.depth_noise
    if cfg.depth_outliers > 0:
        m = rng.rand(len(t)) < cfg.depth_outliers
        t[m] = rng.uniform(cfg.near, cfg.far, m.sum()).astype(np.float32)
    n = len(t)
    return dict(ro=np.concatenate(ros), rd=np.concatenate(rds), t=t,
                w=np.ones(n, np.float32), sigma=np.full(n, cfg.ks_sigma, np.float32),
                stats=dict(n_rays=int(n), per_view=float(n / max(1, len(ts))),
                           target_mae_vs_clean=float(np.abs(t - clean).mean()) if n else 0.0))


# =============================================================================
# COLMAP readers (binary model + database)
# =============================================================================
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
                 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
                 8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


def _rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def read_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        for _ in range(_rd(f, "<Q")[0]):
            cid, model, w, h = _rd(f, "<iiQQ")
            name, npar = CAMERA_MODELS[model]
            cams[cid] = dict(model=name, width=w, height=h, params=np.array(_rd(f, "<" + "d" * npar)))
    return cams


def read_images_bin(path):
    imgs = {}
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
    with open(path, "rb") as f:
        for _ in range(_rd(f, "<Q")[0]):
            p = _rd(f, "<idddddddi")
            name = b""
            c = f.read(1)
            while c != b"\x00":
                name += c
                c = f.read(1)
            n2d = _rd(f, "<Q")[0]
            arr = np.frombuffer(f.read(24 * n2d), dtype=dt)
            imgs[p[0]] = dict(qvec=np.array(p[1:5]), tvec=np.array(p[5:8]), camera_id=p[8],
                              name=name.decode(), xys=np.stack([arr["x"], arr["y"]], -1), p3d=arr["id"].copy())
    return imgs


def read_points3d_bin(path):
    pts = {}
    with open(path, "rb") as f:
        for _ in range(_rd(f, "<Q")[0]):
            pid, x, y, z, r, g, b, err = _rd(f, "<QdddBBBd")
            tl = _rd(f, "<Q")[0]
            track = np.frombuffer(f.read(8 * tl), dtype="<i4").reshape(-1, 2)
            pts[pid] = dict(xyz=np.array([x, y, z]), rgb=(r, g, b), error=err, track=track)
    return pts


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_database(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    names = {iid: name for iid, name in con.execute("SELECT image_id, name FROM images")}
    kps = {}
    for iid, rows, cols, data in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
        if data is not None and rows > 0:
            kps[iid] = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].astype(np.float64)
    matches = {}
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    table = "two_view_geometries" if "two_view_geometries" in tables else "inlier_matches"
    for pid, rows, cols, data in con.execute(f"SELECT pair_id, rows, cols, data FROM {table}"):
        if data is not None and rows > 0:
            i2 = pid % 2147483647
            i1 = (pid - i2) // 2147483647
            matches[(int(i1), int(i2))] = np.frombuffer(data, np.uint32).reshape(rows, cols)
    con.close()
    return names, kps, matches


def undistort_normalized(xy, cam):
    """Pixel keypoints -> undistorted normalized camera coordinates (COLMAP conventions)."""
    m, p = cam["model"], cam["params"]
    k1 = k2 = p1 = p2 = 0.0
    if m == "SIMPLE_PINHOLE":
        fx = fy = p[0]; cx, cy = p[1], p[2]
    elif m == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    elif m == "SIMPLE_RADIAL":
        fx = fy = p[0]; cx, cy, k1 = p[1], p[2], p[3]
    elif m == "RADIAL":
        fx = fy = p[0]; cx, cy, k1, k2 = p[1], p[2], p[3], p[4]
    elif m == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p[:8]
    else:
        raise NotImplementedError(m)
    u, v = (xy[:, 0] - cx) / fx, (xy[:, 1] - cy) / fy
    x, y = u.copy(), v.copy()
    for _ in range(30):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (u - dx) / rad, (v - dy) / rad
    return np.stack([x, y], -1), 0.5 * (fx + fy)


# =============================================================================
# LLFF
# =============================================================================
def _normalize(v):
    return v / np.linalg.norm(v)


def _viewmatrix(z, up, pos):
    vec2 = _normalize(z)
    vec0 = _normalize(np.cross(up, vec2))
    vec1 = _normalize(np.cross(vec2, vec0))
    return np.stack([vec0, vec1, vec2, pos], 1)


def _recenter(poses):
    center = poses[:, :3, 3].mean(0)
    c2w = _viewmatrix(poses[:, :3, 2].sum(0), poses[:, :3, 1].sum(0), center)
    c2w = np.concatenate([c2w, [[0, 0, 0, 1.0]]], 0)
    bottom = np.tile(np.array([[[0, 0, 0, 1.0]]]), [poses.shape[0], 1, 1])
    p4 = np.concatenate([poses[:, :3, :4], bottom], 1)
    return (np.linalg.inv(c2w) @ p4)[:, :3, :4], c2w


def load_llff(basedir, factor=8, bd_factor=0.75):
    """Same conventions as the official nerf-pytorch load_llff_data (no spherify).
    Returns images, recentered c2w poses [N,3,4] (OpenGL: x right, y up, z back),
    scaled bounds, (H, W, focal), and the (scale, recenter matrix) that map
    COLMAP world points into this frame."""
    pb = np.load(os.path.join(basedir, "poses_bounds.npy"))
    poses = pb[:, :15].reshape(-1, 3, 5).astype(np.float64)       # [N,3,5] cols: down,right,back,t,hwf
    bds = pb[:, 15:].astype(np.float64)
    imgdir = os.path.join(basedir, f"images_{factor}" if factor > 1 else "images")
    files = sorted(f for f in glob.glob(os.path.join(imgdir, "*")) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if len(files) != len(poses):
        raise RuntimeError(f"{len(files)} images in {imgdir} but {len(poses)} poses")
    imgs = np.stack([imageio.imread(f)[..., :3] for f in files]).astype(np.float32) / 255.0
    H, W = imgs.shape[1:3]
    focal = poses[0, 2, 4] / factor
    poses = np.concatenate([poses[:, :, 1:2], -poses[:, :, 0:1], poses[:, :, 2:4]], 2)  # -> right, up, back, t
    sc = 1.0 / (bds.min() * bd_factor)
    poses[:, :, 3] *= sc
    bds = bds * sc
    poses, c2w_avg = _recenter(poses)
    return imgs, poses.astype(np.float32), bds, (int(H), int(W), float(focal)), sc, c2w_avg, files


def llff_split(n_imgs, n_views, hold=8):
    """Standard few-shot LLFF protocol (RegNeRF / DS-NeRF): every 8th image is test,
    training views are evenly spaced among the rest."""
    i_test = np.arange(n_imgs)[::hold]
    i_pool = np.array([i for i in range(n_imgs) if i not in set(i_test)])
    sub = np.linspace(0, len(i_pool) - 1, n_views).round().astype(int)
    return i_pool[sub], i_test


def colmap_to_nerf_world(X, sc, c2w_avg):
    Xh = np.concatenate([X * sc, np.ones((len(X), 1))], 1)
    return (np.linalg.inv(c2w_avg) @ Xh.T).T[:, :3]


def project_points(Xw, c2w, H, W, focal):
    """World points -> pixel coords (NeRF get_rays convention) and camera depth."""
    R, o = c2w[:3, :3], c2w[:3, 3]
    pc = (Xw - o) @ R                       # camera coords: x right, y up, z back
    D = -pc[:, 2]
    x = focal * pc[:, 0] / D + W * 0.5
    y = -focal * pc[:, 1] / D + H * 0.5
    return x, y, D


def rays_to_points(Xw, c2w):
    """Ray from the camera centre through each point, with rd scaled so its camera-z is -1
    (same convention as get_rays). The point is then at t = camera depth D."""
    R, o = c2w[:3, :3], c2w[:3, 3]
    v = Xw - o
    D = -(v @ R)[:, 2]
    return np.broadcast_to(o, v.shape).copy(), v / D[:, None], D


def ndc_target(Xw, near=1.0):
    """NDC ray parameter at which the ray reaches world point X (t = 1 + near / X_z)."""
    return 1.0 + near / Xw[:, 2]


def load_colmap_model(basedir):
    sp = os.path.join(basedir, "sparse", "0")
    return (read_cameras_bin(os.path.join(sp, "cameras.bin")), read_images_bin(os.path.join(sp, "images.bin")),
            read_points3d_bin(os.path.join(sp, "points3D.bin")))


def check_llff_alignment(cimgs, poses, sc, c2w_avg):
    """Max distance between COLMAP camera centres (mapped into the NeRF frame) and poses_bounds centres."""
    names = sorted(v["name"] for v in cimgs.values())
    by_name = {v["name"]: v for v in cimgs.values()}
    C = []
    for n in names:
        im = by_name[n]
        R = qvec2rotmat(im["qvec"])
        C.append(-R.T @ im["tvec"])
    C = colmap_to_nerf_world(np.array(C), sc, c2w_avg)
    return float(np.abs(C - poses[:, :3, 3]).max()), names


def triangulate_training_points(basedir, train_names, cams, cimgs, max_reproj=2.0, min_angle=1.0):
    """Leak-free sparse depth: tracks are built only from feature matches *between training
    images* (COLMAP database), then triangulated with the known poses (DLT) and filtered by
    reprojection error, cheirality and triangulation angle.
    Returns list of (X_colmap[3], mean_reproj_err_px, [image names], [keypoint idx]) for kept points."""
    names, kps, matches = read_database(os.path.join(basedir, "database.db"))
    name2db = {n: i for i, n in names.items()}
    by_name = {v["name"]: v for v in cimgs.values()}
    tids = [name2db[n] for n in train_names]
    tset = set(tids)
    # union-find over (image, keypoint) nodes
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent.setdefault(a, a); parent.setdefault(b, b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for (i1, i2), m in matches.items():
        if i1 in tset and i2 in tset:
            for k1, k2 in m[:, :2]:
                union((i1, int(k1)), (i2, int(k2)))
    tracks = {}
    for node in parent:
        tracks.setdefault(find(node), []).append(node)

    # per-image undistorted normalized keypoints and w2c
    cam_data = {}
    for iid in tids:
        im = by_name[names[iid]]
        cam = cams[im["camera_id"]]
        xy_n, f = undistort_normalized(kps[iid], cam)
        R = qvec2rotmat(im["qvec"]); t = im["tvec"]
        cam_data[iid] = (xy_n, f, R, t, -R.T @ t)

    out = []
    for obs in tracks.values():
        imgs_in = [o[0] for o in obs]
        if len(obs) < 2 or len(set(imgs_in)) != len(imgs_in):
            continue                          # inconsistent track (two keypoints in one image)
        A = []
        for iid, k in obs:
            xy_n, f, R, t, C = cam_data[iid]
            P = np.concatenate([R, t[:, None]], 1)
            x, y = xy_n[k]
            A += [x * P[2] - P[0], y * P[2] - P[1]]
        _, _, Vt = np.linalg.svd(np.array(A))
        Xh = Vt[-1]
        if abs(Xh[3]) < 1e-12:
            continue
        X = Xh[:3] / Xh[3]
        errs, rays, ok = [], [], True
        for iid, k in obs:
            xy_n, f, R, t, C = cam_data[iid]
            pc = R @ X + t
            if pc[2] <= 0:
                ok = False; break
            errs.append(f * np.linalg.norm(pc[:2] / pc[2] - xy_n[k]))
            rays.append(_normalize(X - C))
        if not ok:
            continue
        ang = max(math.degrees(math.acos(np.clip(rays[a] @ rays[b], -1, 1)))
                  for a in range(len(rays)) for b in range(a + 1, len(rays)))
        e = float(np.mean(errs))
        if e <= max_reproj and ang >= min_angle:
            out.append((X, e, [names[i] for i in imgs_in], [k for _, k in obs]))
    return out


def full_model_training_points(cimgs, points, train_names):
    """Fallback (no database.db): COLMAP points seen by >= 2 training views.
    NOTE: their 3D positions were optimised with *all* images (mild information leak)."""
    id2name = {k: v["name"] for k, v in cimgs.items()}
    tset = set(train_names)
    out = []
    for p in points.values():
        seen = sorted({id2name[i] for i in p["track"][:, 0] if id2name.get(i) in tset})
        if len(seen) >= 2:
            out.append((p["xyz"], float(p["error"]), seen, None))
    return out


def compare_to_full_model(tri, cimgs, points, sc, c2w_avg, poses_by_name):
    """Noise level of train-only sparse depth: for every observation of a triangulated point,
    look up the all-view SfM point attached to the *same keypoint* (images.bin keeps database
    keypoint order) and compare camera depths. Returns relative depth differences."""
    by_name = {v["name"]: v for v in cimgs.values()}
    rel = []
    for X, e, seen, kps in tri:
        if kps is None:
            continue
        Xw = colmap_to_nerf_world(X[None], sc, c2w_avg)
        for n, k in zip(seen, kps):
            pid = by_name[n]["p3d"][k]
            if pid < 0 or pid not in points:
                continue
            Yw = colmap_to_nerf_world(points[pid]["xyz"][None], sc, c2w_avg)
            _, _, Dx = rays_to_points(Xw, poses_by_name[n])
            _, _, Dy = rays_to_points(Yw, poses_by_name[n])
            rel.append(abs(Dx[0] - Dy[0]) / Dy[0])
    return np.array(rel)


def prepare_llff(cfg):
    basedir = os.path.join(cfg.data_dir, cfg.scene)
    imgs, poses, bds, (H, W, focal), sc, c2w_avg, files = load_llff(basedir, cfg.factor)
    train_idx, test_idx = llff_split(len(imgs), cfg.n_views, cfg.llffhold)
    if cfg.eval_max:
        test_idx = test_idx[:cfg.eval_max]
    data = dict(hwf=(H, W, focal), ndc_hwf=(H, W, focal), files=files,
                train_idx=train_idx, train_imgs=imgs[train_idx], train_poses=poses[train_idx],
                eval_idx=test_idx, eval_imgs=imgs[test_idx], eval_poses=poses[test_idx],
                sc=sc, c2w_avg=c2w_avg, all_poses=poses)
    sp = os.path.join(basedir, "sparse", "0")
    if os.path.isdir(sp):
        cams, cimgs, points = load_colmap_model(basedir)
        err, names = check_llff_alignment(cimgs, poses, sc, c2w_avg)
        if err > 1e-3:
            raise RuntimeError(f"COLMAP model and poses_bounds.npy disagree (max centre error {err:.2e})")
        data.update(colmap=(cams, cimgs, points), sorted_names=names)
    return data


def build_llff_depth_set(cfg, data):
    cams, cimgs, points = data["colmap"]
    names = data["sorted_names"]
    train_names = [names[i] for i in data["train_idx"]]
    basedir = os.path.join(cfg.data_dir, cfg.scene)
    mode = cfg.colmap_mode
    if mode == "auto":
        mode = "triangulate" if os.path.exists(os.path.join(basedir, "database.db")) else "full_model"
    if mode == "triangulate":
        pts = triangulate_training_points(basedir, train_names, cams, cimgs, cfg.max_reproj, cfg.min_tri_angle)
    else:
        pts = full_model_training_points(cimgs, points, train_names)
    name2pose = {n: data["all_poses"][i] for i, n in enumerate(names)}
    ros, rds, ts, errs = [], [], [], []
    for X, e, seen, _ in pts:
        Xw = colmap_to_nerf_world(X[None], data["sc"], data["c2w_avg"])
        if Xw[0, 2] >= -1.01:                       # must lie beyond the NDC near plane
            continue
        for n in seen:
            ro, rd, D = rays_to_points(Xw, name2pose[n])
            if D[0] <= 0:
                continue
            ros.append(ro[0]); rds.append(rd[0]); ts.append(ndc_target(Xw)[0]); errs.append(e)
    errs = np.array(errs, np.float32)
    if len(errs) == 0:
        raise RuntimeError("no sparse depth points for these training views")
    w = 2.0 * np.exp(-(errs / errs.mean()) ** 2) if cfg.use_conf else np.ones_like(errs)
    return dict(ro=np.array(ros, np.float32), rd=np.array(rds, np.float32), t=np.array(ts, np.float32),
                w=w.astype(np.float32), sigma=np.full(len(errs), cfg.ks_sigma, np.float32),
                stats=dict(mode=mode, n_points=len(pts), n_rays=int(len(errs)),
                           per_view=float(len(errs) / len(train_names)), mean_reproj_px=float(errs.mean())))


def llff_heldout_points(data, min_track=3, max_err=1.0):
    """Full-model COLMAP points observed in the *test* images -> rays + NDC targets.
    Used only for evaluation (geometric consistency on real data, where no GT exists)."""
    cams, cimgs, points = data["colmap"]
    names = data["sorted_names"]
    test_names = {names[i]: i for i in data["eval_idx"]}
    id2name = {k: v["name"] for k, v in cimgs.items()}
    ros, rds, ts, view = [], [], [], []
    for p in points.values():
        if len(p["track"]) < min_track or p["error"] > max_err:
            continue
        Xw = colmap_to_nerf_world(p["xyz"][None], data["sc"], data["c2w_avg"])
        if Xw[0, 2] >= -1.01:
            continue
        for iid in set(p["track"][:, 0].tolist()):
            n = id2name.get(iid)
            if n in test_names:
                ro, rd, D = rays_to_points(Xw, data["all_poses"][test_names[n]])
                if D[0] > 0:
                    ros.append(ro[0]); rds.append(rd[0]); ts.append(ndc_target(Xw)[0]); view.append(test_names[n])
    return dict(ro=np.array(ros, np.float32).reshape(-1, 3), rd=np.array(rds, np.float32).reshape(-1, 3),
                t=np.array(ts, np.float32), view=np.array(view))


# =============================================================================
# Geometry utilities
# =============================================================================
def backproject(depth, mask, c2w, H, W, focal):
    ro, rd = get_rays(H, W, focal, torch.as_tensor(c2w, dtype=torch.float32))
    ro, rd = ro.numpy(), rd.numpy()
    return (ro + rd * depth[..., None])[mask]


def voxel_down(p, vox):
    if len(p) == 0:
        return p
    _, idx = np.unique(np.floor(p / vox).astype(np.int64), axis=0, return_index=True)
    return p[idx]


def chamfer_metrics(pred, gt, tau):
    from scipy.spatial import cKDTree
    if len(pred) == 0 or len(gt) == 0:
        return dict(accuracy=float("nan"), completeness=float("nan"), chamfer=float("nan"),
                    precision=0.0, recall=0.0, fscore=0.0)
    d_pg = cKDTree(gt).query(pred, workers=-1)[0]      # accuracy: pred -> GT
    d_gp = cKDTree(pred).query(gt, workers=-1)[0]      # completeness: GT -> pred
    P, R = float((d_pg < tau).mean()), float((d_gp < tau).mean())
    return dict(accuracy=float(d_pg.mean()), completeness=float(d_gp.mean()),
                chamfer=float(0.5 * (d_pg.mean() + d_gp.mean())),
                precision=P, recall=R, fscore=float(2 * P * R / (P + R + 1e-12)))


def depth_metrics(pred, gt, mask):
    p, g = pred[mask], gt[mask]
    if len(g) == 0:
        return dict(depth_mae=float("nan"), depth_rmse=float("nan"), depth_absrel=float("nan"))
    e = p - g
    return dict(depth_mae=float(np.abs(e).mean()), depth_rmse=float(np.sqrt((e ** 2).mean())),
                depth_absrel=float((np.abs(e) / g).mean()))


def write_ply(path, pts, rgb=None):
    pts = np.asarray(pts, np.float32)
    with open(path, "wb") as f:
        hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {len(pts)}",
               "property float x", "property float y", "property float z"]
        if rgb is not None:
            hdr += ["property uchar red", "property uchar green", "property uchar blue"]
        f.write(("\n".join(hdr + ["end_header"]) + "\n").encode())
        if rgb is None:
            f.write(pts.tobytes())
        else:
            dt = np.dtype([("p", "<f4", 3), ("c", "u1", 3)])
            a = np.empty(len(pts), dt); a["p"] = pts; a["c"] = rgb
            f.write(a.tobytes())


def read_ply(path):
    with open(path, "rb") as f:
        n, has_rgb = 0, False
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"): n = int(line.split()[-1])
            if "red" in line: has_rgb = True
            if line == "end_header": break
        if has_rgb:
            a = np.frombuffer(f.read(), np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), count=n)
            return a["p"].copy()
        return np.frombuffer(f.read(), np.float32, count=3 * n).reshape(n, 3).copy()


def colorize(x, lo, hi, mask=None, cmap="turbo"):
    import matplotlib
    v = np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)
    rgb = matplotlib.colormaps[cmap](v)[..., :3]
    if mask is not None:
        rgb[~mask] = 1.0
    return (rgb * 255).astype(np.uint8)


# =============================================================================
# Training / evaluation
# =============================================================================
_LPIPS = None


def get_lpips(dev):
    global _LPIPS
    if _LPIPS is None:
        import lpips
        _LPIPS = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
    return _LPIPS


def image_metrics(pred, gt, dev):
    from skimage.metrics import structural_similarity
    psnr = float(-10.0 * np.log10(np.mean((pred - gt) ** 2)))
    ssim = float(structural_similarity(pred, gt, channel_axis=2, data_range=1.0))
    to_t = lambda x: torch.tensor(x, device=dev).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        lp = float(get_lpips(dev)(to_t(pred), to_t(gt)).item())
    return dict(psnr=psnr, ssim=ssim, lpips=lp)


CKPT_EVERY = 2000          # iterations between resumable training checkpoints (0 disables)
STATE_FILE = "train_state.pt"


def _save_state(path, it, coarse, fine, opt, hist, elapsed, cfg):
    state = {"it": it, "coarse": coarse.state_dict(), "fine": fine.state_dict(), "opt": opt.state_dict(),
             "hist": hist, "elapsed": elapsed, "config": asdict(cfg),
             "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state(),
             "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)          # atomic: an interruption mid-save never leaves a corrupt checkpoint


def train(cfg, data, dev, depth_set=None, outdir=None, ckpt_every=None):
    """Train coarse+fine NeRF. If `outdir` is given, a resumable checkpoint is written every
    `ckpt_every` iterations to <outdir>/train_state.pt and picked up automatically next time."""
    ckpt_every = CKPT_EVERY if ckpt_every is None else ckpt_every
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    H, W, focal = data["hwf"]
    ndc = data["ndc_hwf"]
    N = len(data["train_idx"])
    rgb_all = torch.tensor(data["train_imgs"], device=dev)
    rays = torch.stack([torch.stack(get_rays(H, W, focal, torch.tensor(p, device=dev)), 0)
                        for p in data["train_poses"]], 0)              # [N,2,H,W,3]
    coarse, fine = NeRF().to(dev), NeRF().to(dev)
    opt = torch.optim.Adam(list(coarse.parameters()) + list(fine.parameters()), lr=cfg.lr)

    ds = None
    if cfg.lam > 0 and depth_set is not None and len(depth_set["t"]) > 0:
        ds = {k: torch.tensor(depth_set[k], device=dev) for k in ("ro", "rd", "t", "w", "sigma")}
    rkw = dict(white_bkgd=cfg.white_bkgd, noise_std=cfg.raw_noise_std, ndc_hwf=ndc)

    hist, start, prev_elapsed = [], 1, 0.0
    spath = os.path.join(outdir, STATE_FILE) if outdir else None
    if spath and os.path.exists(spath):
        st = torch.load(spath, map_location="cpu", weights_only=False)   # RNG states must stay on CPU
        if st["config"] == asdict(cfg):
            coarse.load_state_dict(st["coarse"]); fine.load_state_dict(st["fine"]); opt.load_state_dict(st["opt"])
            hist, start, prev_elapsed = st["hist"], st["it"] + 1, st["elapsed"]
            torch.set_rng_state(st["rng_torch"]); np.random.set_state(st["rng_numpy"])
            if st["rng_cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(st["rng_cuda"])
            print(f"[resume] {cfg.run_name()} from iteration {st['it']} / {cfg.iters}")
        else:
            print(f"[warn] {spath} was written with a different config; starting from scratch")

    t0 = time.time()
    pbar = tqdm(range(start, cfg.iters + 1), desc=cfg.run_name(), leave=False, initial=start - 1, total=cfg.iters)
    for it in pbar:
        coarse.train(); fine.train()
        if it <= cfg.precrop_iters:
            dh, dw = int(H // 2 * cfg.precrop_frac), int(W // 2 * cfg.precrop_frac)
            ys = torch.randint(H // 2 - dh, H // 2 + dh, (cfg.batch,), device=dev)
            xs = torch.randint(W // 2 - dw, W // 2 + dw, (cfg.batch,), device=dev)
        else:
            ys = torch.randint(0, H, (cfg.batch,), device=dev)
            xs = torch.randint(0, W, (cfg.batch,), device=dev)
        vi = torch.randint(0, N, (cfg.batch,), device=dev)
        ro, rd, tgt = rays[vi, 0, ys, xs], rays[vi, 1, ys, xs], rgb_all[vi, ys, xs]

        nb = cfg.batch
        if ds is not None:            # depth rays ride along in the same forward pass
            j = torch.randint(0, len(ds["t"]), (cfg.depth_batch,), device=dev)
            ro, rd = torch.cat([ro, ds["ro"][j]]), torch.cat([rd, ds["rd"][j]])
        out_all = render_rays(coarse, fine, ro, rd, cfg.near, cfg.far, cfg.N_samples, cfg.N_importance,
                              perturb=True, **rkw)
        out = {k: v[:nb] for k, v in out_all.items()}
        loss_f = F.mse_loss(out["rgb"], tgt)
        loss = loss_f + F.mse_loss(out["rgb_c"], tgt)

        ld = torch.zeros((), device=dev)
        if ds is not None:
            od = {k: v[nb:] for k, v in out_all.items()}
            args = (ds["t"][j], ds["w"][j], ds["sigma"][j], cfg.huber_delta)
            ld = depth_loss(cfg.depth_loss, od["depth"], od["w"], od["z"], *args)
            if cfg.depth_on_coarse:
                ld = ld + depth_loss(cfg.depth_loss, od["depth_c"], od["w_c"], od["z_c"], *args)
            loss = loss + cfg.lam * ld

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (0.1 ** (it / cfg.iters))

        if it % 100 == 0 or it == cfg.iters:
            psnr = float(-10.0 * torch.log10(loss_f.detach()))
            hist.append(dict(it=it, loss=float(loss.item()), loss_depth=float(ld.item()), train_psnr=psnr))
            pbar.set_postfix(psnr=f"{psnr:.2f}", ld=f"{ld.item():.4f}")
        if spath and ckpt_every and (it % ckpt_every == 0 or it == cfg.iters):
            _save_state(spath, it, coarse, fine, opt, hist, prev_elapsed + time.time() - t0, cfg)
    return coarse, fine, prev_elapsed + time.time() - t0, hist


@torch.no_grad()
def evaluate_synthetic(cfg, data, coarse, fine, dev, outdir):
    coarse.eval(); fine.eval()
    H, W, focal = data["hwf"]
    per, pred_pts, gt_pts = [], [], []
    D, A = [], []
    for k in tqdm(range(len(data["eval_idx"])), desc="eval", leave=False):
        c2w = data["eval_poses"][k]
        rgb, depth, acc = render_image(coarse, fine, torch.tensor(c2w, device=dev), H, W, focal, cfg)
        rgb, depth, acc = rgb.cpu().numpy(), depth.cpu().numpy(), acc.cpu().numpy()
        gt, gtd, gtm = data["eval_imgs"][k], data["eval_depth"][k], data["eval_mask"][k]
        m = dict(idx=k, frame=int(data["eval_idx"][k]), **image_metrics(rgb, gt, dev), **depth_metrics(depth, gtd, gtm))
        per.append(m)
        occ = acc > 0.5
        pred_pts.append(backproject(depth / np.maximum(acc, 1e-6), occ, c2w, H, W, focal))
        gt_pts.append(backproject(gtd, gtm, c2w, H, W, focal))
        D.append(depth); A.append(acc)
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_pred.png"), (rgb * 255).astype(np.uint8))
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_gt.png"), (gt * 255).astype(np.uint8))
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_depth.png"),
                        colorize(depth / np.maximum(acc, 1e-6), cfg.near, cfg.far, occ))
    P = voxel_down(np.concatenate(pred_pts), cfg.voxel)
    G = voxel_down(np.concatenate(gt_pts), cfg.voxel)
    geo = chamfer_metrics(P, G, cfg.fscore_tau)
    np.savez_compressed(os.path.join(outdir, "eval_maps.npz"), depth=np.stack(D).astype(np.float16),
                        acc=np.stack(A).astype(np.float16), gt_depth=data["eval_depth"].astype(np.float16),
                        gt_mask=data["eval_mask"], frames=data["eval_idx"])
    rng = np.random.RandomState(0)
    write_ply(os.path.join(outdir, "pred_points.ply"), P[rng.permutation(len(P))[:200000]])
    write_ply(os.path.join(outdir, "gt_points.ply"), G[rng.permutation(len(G))[:200000]])
    mean = {k: float(np.nanmean([p[k] for p in per]))
            for k in ("psnr", "ssim", "lpips", "depth_mae", "depth_rmse", "depth_absrel")}
    mean.update(geo)
    mean.update(n_pred_points=int(len(P)), n_gt_points=int(len(G)))
    return mean, per


@torch.no_grad()
def evaluate_llff(cfg, data, coarse, fine, dev, outdir):
    coarse.eval(); fine.eval()
    H, W, focal = data["hwf"]
    ndc = data["ndc_hwf"]
    per, D, A = [], [], []
    for k in tqdm(range(len(data["eval_idx"])), desc="eval", leave=False):
        c2w = data["eval_poses"][k]
        rgb, depth, acc = render_image(coarse, fine, torch.tensor(c2w, device=dev), H, W, focal, cfg, ndc)
        rgb, depth, acc = rgb.cpu().numpy(), depth.cpu().numpy(), acc.cpu().numpy()
        gt = data["eval_imgs"][k]
        per.append(dict(idx=k, frame=int(data["eval_idx"][k]), **image_metrics(rgb, gt, dev)))
        D.append(depth); A.append(acc)
        disp = 1.0 - depth                      # NDC: 1 - t = 1/|Z|  (inverse depth)
        lo, hi = np.percentile(disp, [1, 99])
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_pred.png"), (rgb * 255).astype(np.uint8))
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_gt.png"), (gt * 255).astype(np.uint8))
        imageio.imwrite(os.path.join(outdir, f"test_{k:03d}_disp.png"), colorize(disp, lo, hi))
    np.savez_compressed(os.path.join(outdir, "eval_maps.npz"), depth=np.stack(D).astype(np.float16),
                        acc=np.stack(A).astype(np.float16), frames=data["eval_idx"])
    mean = {k: float(np.mean([p[k] for p in per])) for k in ("psnr", "ssim", "lpips")}
    if "colmap" in data:                        # depth consistency with held-out COLMAP points
        hp = llff_heldout_points(data)
        if len(hp["t"]):
            o = render_rays_chunked(coarse, fine, torch.tensor(hp["ro"], device=dev),
                                    torch.tensor(hp["rd"], device=dev), cfg, ndc)
            tp = o["depth"].cpu().numpy().clip(0, 0.999)
            Zp, Zg = 1.0 / (1.0 - tp), 1.0 / (1.0 - hp["t"])        # |Z| in scaled scene units
            rel = np.abs(Zp - Zg) / Zg
            mean.update(heldout_absrel=float(rel.mean()), heldout_absrel_median=float(np.median(rel)),
                        heldout_t_mae=float(np.abs(tp - hp["t"]).mean()), n_heldout_points=int(len(rel)))
    return mean, per


def run(cfg, force=False, dev=None):
    """Train + evaluate one configuration. Skips if results.json already exists."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    outdir = cfg.outdir()
    rpath = os.path.join(outdir, "results.json")
    if os.path.exists(rpath) and not force:
        print(f"[skip] {cfg.run_name()} (results exist)")
        return json.load(open(rpath))
    os.makedirs(outdir, exist_ok=True)
    print(f"[run ] {cfg.run_name()}")

    if cfg.dataset == "synthetic":
        data = prepare_synthetic(cfg)
        dset = build_synthetic_depth_set(cfg, data) if cfg.lam > 0 else None
    else:
        data = prepare_llff(cfg)
        dset = build_llff_depth_set(cfg, data) if cfg.lam > 0 else None

    coarse, fine, ttime, hist = train(cfg, data, dev, dset, outdir=outdir)
    torch.save({"coarse": coarse.state_dict(), "fine": fine.state_dict(), "config": asdict(cfg)},
               os.path.join(outdir, "ckpt.pt"))
    t1 = time.time()
    if cfg.dataset == "synthetic":
        mean, per = evaluate_synthetic(cfg, data, coarse, fine, dev, outdir)
    else:
        mean, per = evaluate_llff(cfg, data, coarse, fine, dev, outdir)
    res = dict(config=asdict(cfg), run=cfg.run_name(), train_views=[int(i) for i in data["train_idx"]],
               eval_views=[int(i) for i in data["eval_idx"]],
               depth_stats=(dset or {}).get("stats", {}), train_time_s=ttime, eval_time_s=time.time() - t1,
               mean=mean, per_image=per)
    json.dump(res, open(rpath, "w"), indent=2)
    json.dump(hist, open(os.path.join(outdir, "history.json"), "w"))
    msg = " | ".join(f"{k} {mean[k]:.4f}" for k in ("psnr", "ssim", "lpips", "depth_mae", "chamfer", "heldout_absrel")
                     if k in mean)
    print(f"[done] {cfg.run_name()} | {ttime / 60:.1f} min | {msg}")
    spath = os.path.join(outdir, STATE_FILE)
    if os.path.exists(spath):
        os.remove(spath)           # run is complete; ckpt.pt keeps the final weights
    del coarse, fine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def load_models(run_dir, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=dev, weights_only=False)
    coarse, fine = NeRF().to(dev), NeRF().to(dev)
    coarse.load_state_dict(ck["coarse"]); fine.load_state_dict(ck["fine"])
    coarse.eval(); fine.eval()
    cfg = Config(**{f.name: ck["config"][f.name] for f in fields(Config) if f.name in ck["config"]})
    return coarse, fine, cfg


# =============================================================================
# Results collection
# =============================================================================
CFG_COLS = ["dataset", "scene", "n_views", "seed", "iters", "lam", "depth_loss", "depth_frac",
            "depth_noise", "depth_outliers", "use_conf", "colmap_mode", "tag"]


def collect_results(*roots):
    import pandas as pd
    rows = []
    for root in roots:
        for f in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
            r = json.load(open(f))
            c = r["config"]
            row = {k: c.get(k) for k in CFG_COLS}
            row.update(r["mean"])
            row.update(run=r["run"], root=root, train_min=r["train_time_s"] / 60)
            for k, v in r.get("depth_stats", {}).items():
                row[f"ds_{k}"] = v
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["method"] = np.where(df["lam"] == 0, "baseline", "depth")
    return df


def collect_phase1(root="results/exp01_baseline/runs"):
    import pandas as pd
    rows = []
    for f in glob.glob(os.path.join(root, "*", "results.json")):
        r = json.load(open(f))
        rows.append(dict(scene=r["scene"], n_views=r["n_views"], seed=r["seed"], iters=r["iters"],
                         **r["mean"], train_min=r["train_time_s"] / 60))
    return pd.DataFrame(rows).sort_values(["scene", "n_views"]) if rows else pd.DataFrame()


def per_image_table(*roots):
    import pandas as pd
    rows = []
    for root in roots:
        for f in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
            r = json.load(open(f))
            c = r["config"]
            for p in r["per_image"]:
                rows.append(dict(run=r["run"], **{k: c.get(k) for k in CFG_COLS}, **p))
    return pd.DataFrame(rows)
