"""Person depth from the silhouette (CD-H): the body's size is fixed, so if our body sits too far along the camera ray
its projection is smaller than the tracked person mask (SAM2 person_mask), and too near it is larger.

Per frame with a visible person, a shift along the ray through the body's centre is fitted on the GPU to two
truncated 2D distances at --res: projected body vertices must fall inside the person (or object: it occludes the
body) mask, and the person mask's pixels must be covered. A temporal smoothness term ties consecutive frames; the
per-frame shifts are then Gaussian-smoothed (--sigma) so only the slow drift is kept, and the root translation moves
by that shift (pose[:, :3], through the root Jacobian as in floor_constrain.py). --move-object moves the object with
the body (keeps their relation). Truth not used.
    python scripts/track1/human_silhouette_depth.py --pred <dir> --out <dir> --work <run dir> [...] --kit /k \
        --mhr-model data/weights/mhr_official/mhr_model.pt
(v2d_cari4d image; a run dir holds ep<NNN>/ with episode_<N>_masks_k0.h5 and cari4d/.../depth/moge2/intrinsics.pkl)"""
import argparse, json, pickle, shutil, sys
from pathlib import Path
import cv2, h5py, numpy as np, torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("--pred", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--work", type=Path, nargs="+", required=True)
ap.add_argument("--kit", type=Path, required=True)
ap.add_argument("--mhr-model", type=Path, required=True)
ap.add_argument("--episodes", type=int, nargs="*")
ap.add_argument("--res", type=float, default=0.25)
ap.add_argument("--trunc", type=float, default=10.0, help="px at --res")
ap.add_argument("--min-area", type=int, default=5000, help="person mask px at full res")
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--w-smooth", type=float, default=50.0, help="per m^2 between consecutive frames")
ap.add_argument("--sigma", type=float, default=30.0, help="frames; smoothing of the fitted shift")
ap.add_argument("--strength", type=float, default=1.0)
ap.add_argument("--max-shift", type=float, default=0.3, help="m")
ap.add_argument("--move-object", type=int, default=1)
a = ap.parse_args()
sys.path.insert(0, str(a.kit / "tools/track1"))
from mesh_to_mhr_params import MHR
dev = "cuda"
mhr = MHR(a.mhr_model, dev, chunk=128, precision="float32")


def find(ep):
    for w in a.work:
        W = w / f"ep{ep:03d}"
        k = sorted(W.glob("cari4d/episode_*/depth/moge2/intrinsics.pkl"))
        if (W / f"episode_{ep:06d}_masks_k0.h5").exists() and k:
            return W, k[0]
    return None, None


a.out.mkdir(parents=True, exist_ok=True)
rep = {}
for f in sorted(a.pred.glob("episode_*.npz")):
    ep = int(f.stem[8:])
    for extra in f.parent.glob(f.stem + "_*"):
        shutil.copy2(extra, a.out / extra.name)
    d = dict(np.load(f, allow_pickle=True))
    W, kp = find(ep)
    if (a.episodes and ep not in a.episodes) or W is None:
        np.savez(a.out / f.name, **d)
        continue
    seq = f"episode_{ep:06d}"
    Kall = np.asarray(pickle.load(open(kp, "rb"))["per_frame_intrinsics"], float)
    g = h5py.File(W / f"{seq}_masks_k0.h5", "r")[seq]
    pose = torch.tensor(d["pose"]).double().to(dev)
    z = torch.tensor(np.concatenate([d["scales"], d["shape"]]))[None].double().to(dev)
    verts = mhr.run(pose, z)[0].cpu().numpy() / 1000.0          # [T, V, 3] m, camera frame
    T = len(verts)
    sub = np.random.default_rng(0).choice(verts.shape[1], 2000, replace=False)
    frames, dts, revs = [], [], []
    for i in range(min(T, len(Kall))):
        kpp, ko = f"{i:06d}-k0.person_mask.png", f"{i:06d}-k0.obj_rend_mask.png"
        if kpp not in g: continue
        p = g[kpp][()] > 0
        if p.sum() < a.min_area: continue
        o = g[ko][()] > 0 if ko in g else np.zeros_like(p)
        h, w = int(p.shape[0] * a.res), int(p.shape[1] * a.res)
        p = cv2.resize(p.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        o = cv2.resize(o.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        dt = cv2.distanceTransform((~(p | o)).astype(np.uint8), cv2.DIST_L2, 3)
        yx = np.argwhere(p); yx = yx[np.random.default_rng(i).choice(len(yx), 400, replace=len(yx) < 400)]
        frames.append(i); dts.append(np.minimum(dt, a.trunc)); revs.append(yx[:, ::-1].astype(np.float32))
    if len(frames) < 30:
        np.savez(a.out / f.name, **d); print(f"episode {ep}: {len(frames)} person frames, unchanged", flush=True); continue
    fr = np.array(frames); N = len(fr)
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    DT, REV, Kt = tt(np.stack(dts))[:, None], tt(np.stack(revs)), tt(Kall[fr])
    P0 = tt(verts[fr][:, sub])
    c = P0.mean(1, keepdim=True); ray = c / c.norm(dim=-1, keepdim=True)
    hh, ww = DT.shape[-2:]
    dz = torch.zeros(N, device=dev, requires_grad=True)
    adj = tt(np.diff(fr) == 1)
    opt = torch.optim.Adam([dz], lr=0.005)
    for _ in range(a.iters):
        P = P0 + dz[:, None, None] * ray
        zz = P[..., 2].clamp_min(1e-3)
        u = (Kt[:, None, 0, 0] * P[..., 0] / zz + Kt[:, None, 0, 2]) * a.res
        v = (Kt[:, None, 1, 1] * P[..., 1] / zz + Kt[:, None, 1, 2]) * a.res
        grid = torch.stack([u / (ww - 1) * 2 - 1, v / (hh - 1) * 2 - 1], -1)[:, None]
        fwd = F.grid_sample(DT, grid, padding_mode="border", align_corners=True)[:, 0, 0].mean(1)
        rev = torch.cdist(REV, torch.stack([u, v], -1)).min(-1).values.clamp(max=a.trunc).mean(1)
        loss = (fwd + rev).sum() + a.w_smooth * (adj * (dz[1:] - dz[:-1]) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dz.clamp_(-a.max_shift, a.max_shift)
    raw = np.interp(np.arange(T), fr, dz.detach().cpu().numpy())
    sm = a.strength * gaussian_filter1d(raw, a.sigma, mode="nearest")
    cen = verts.mean(1); shift = sm[:, None] * cen / np.linalg.norm(cen, axis=1, keepdims=True)   # [T, 3] m
    J = []
    for ax in range(3):
        dp = torch.zeros_like(pose[:1]); dp[0, ax] = 1.0
        J.append((mhr.run(pose[:1] + dp, z)[0] - mhr.run(pose[:1], z)[0]).mean(1)[0].cpu().numpy() / 1000.0)
    J = np.stack(J, 1)
    d["pose"] = d["pose"].copy()
    d["pose"][:, :3] += (shift @ np.linalg.inv(J).T).astype(d["pose"].dtype)
    if a.move_object:
        d["object_translation"] = (d["object_translation"] + shift).astype(d["object_translation"].dtype)
    np.savez(a.out / f.name, **d)
    rel = sm - sm[fr[0]]
    rep[ep] = {"person_frames": int(N), "shift_mean_cm": round(float(sm.mean()) * 100, 1),
               "drift_range_cm": round(float(rel.max() - rel.min()) * 100, 1)}
    print(f"episode {ep}: " + "  ".join(f"{k} {v}" for k, v in rep[ep].items()), flush=True)
json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "episodes": rep}, open(a.out / "silhouette_depth.json", "w"), indent=1)
