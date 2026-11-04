"""Re-fit the object's rotation (and, with --scale, one size per episode) so its projection overlaps the tracked 2D object mask (SAM2 obj_rend_mask).

Per frame with a visible object, a rotation about the object's own centre (position and depth stay as the earlier
steps set them) is fitted on the GPU to two truncated 2D distances at --res of the image: projected surface points
must fall inside the object mask or behind the person (the hand and body occlude it), and the object mask's pixels
must be covered by projected points. Several starting rotations per frame, then a joint pass with a temporal
smoothness term; a frame keeps its new rotation only if the silhouette IoU (filled triangles, person pixels
ignored) rises by --min-gain. Truth not used.
    python scripts/track1/object_silhouette_rot.py --pred <dir> --out <dir> --work <run dir> [<run dir> ...] --kit /k
(v2d_cari4d image; a run dir holds ep<NNN>/ with episode_<N>_masks_k0.h5 and cari4d/.../depth/moge2/intrinsics.pkl)"""
import argparse, json, pickle, shutil, sys
from pathlib import Path
import cv2, h5py, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tier1_validation import kit_modules

ap = argparse.ArgumentParser()
ap.add_argument("--pred", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--work", type=Path, nargs="+", required=True)
ap.add_argument("--kit", type=Path, required=True)
ap.add_argument("--episodes", type=int, nargs="*")
ap.add_argument("--res", type=float, default=0.25, help="working scale of the image")
ap.add_argument("--trunc", type=float, default=15.0, help="px at --res")
ap.add_argument("--min-area", type=int, default=400, help="object mask px at full res")
ap.add_argument("--iters", type=int, default=120)
ap.add_argument("--w-reg", type=float, default=0.5, help="per rad^2 of correction")
ap.add_argument("--w-smooth", type=float, default=20.0, help="per rad^2 between consecutive frames")
ap.add_argument("--starts-deg", type=float, default=30.0)
ap.add_argument("--scale", type=int, default=1, help="also fit one size factor per episode")
ap.add_argument("--max-scale", type=float, default=1.3)
ap.add_argument("--w-scale", type=float, default=1.0, help="per log-scale^2")
ap.add_argument("--min-iou", type=float, default=0.0, help="leave an episode unchanged if its mean IoU is below this "
                "(a track that far off is wrong in 3D, not just in rotation)")
ap.add_argument("--min-gain", type=float, default=0.02, help="IoU gain a frame needs to keep its new rotation")
a = ap.parse_args()
dev = "cuda"
_, budget_mesh = kit_modules(a.kit)


def find(ep):
    for w in a.work:
        W = w / f"ep{ep:03d}"
        k = sorted(W.glob("cari4d/episode_*/depth/moge2/intrinsics.pkl"))
        if (W / f"episode_{ep:06d}_masks_k0.h5").exists() and k:
            return W, k[0]
    return None, None


def rodrigues(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8); k = w / th
    Kx = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    Kx[..., 0, 1], Kx[..., 0, 2], Kx[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    Kx = Kx - Kx.transpose(-1, -2)
    th = th[..., None]
    return torch.eye(3, device=w.device, dtype=w.dtype) + th.sin() * Kx + (1 - th.cos()) * Kx @ Kx


def iou(Pv, faces, K, obj, per):
    """filled-triangle silhouette IoU at --res, person pixels ignored"""
    z = np.clip(Pv[:, 2], 1e-3, None)
    uv = np.stack([K[0, 0] * Pv[:, 0] / z + K[0, 2], K[1, 1] * Pv[:, 1] / z + K[1, 2]], 1) * a.res
    sil = np.zeros(obj.shape, np.uint8)
    cv2.fillPoly(sil, list(np.round(uv[faces] * 4).astype(np.int32)), 1, shift=2)
    sil, keep = sil.astype(bool), ~per | obj
    inter, union = (sil & obj & keep).sum(), ((sil | obj) & keep).sum()
    return inter / max(union, 1)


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
        if W is None: print(f"episode {ep}: no masks / intrinsics, unchanged", flush=True)
        continue
    seq = f"episode_{ep:06d}"
    Kall = np.asarray(pickle.load(open(kp, "rb"))["per_frame_intrinsics"], float)
    g = h5py.File(W / f"{seq}_masks_k0.h5", "r")[seq]
    mv, mf = budget_mesh(Path(str(f).replace(".npz", "_object.glb")), 4096, 4096)
    loc, faces = np.asarray(mv, float), np.asarray(mf, int)
    pts = loc[np.random.default_rng(0).choice(len(loc), min(1500, len(loc)), replace=False)]
    s = float(np.asarray(d["object_scale"]).reshape(()))
    R = np.asarray(d["object_rotation"], float); t = np.asarray(d["object_translation"], float); T = len(R)
    frames, objs, pers, dts, revs = [], [], [], [], []
    for i in range(min(T, len(Kall))):
        ko, kpp = f"{i:06d}-k0.obj_rend_mask.png", f"{i:06d}-k0.person_mask.png"
        if ko not in g: continue
        o = g[ko][()] > 0
        if o.sum() < a.min_area: continue
        p = g[kpp][()] > 0 if kpp in g else np.zeros_like(o)
        h, w = int(o.shape[0] * a.res), int(o.shape[1] * a.res)
        o = cv2.resize(o.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        p = cv2.resize(p.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if o.sum() < 10: continue
        dt = cv2.distanceTransform((~(o | p)).astype(np.uint8), cv2.DIST_L2, 3)
        yx = np.argwhere(o); yx = yx[np.random.default_rng(i).choice(len(yx), 300, replace=len(yx) < 300)]
        frames.append(i); objs.append(o); pers.append(p); dts.append(np.minimum(dt, a.trunc)); revs.append(yx[:, ::-1].astype(np.float32))
    if len(frames) < 5:
        np.savez(a.out / f.name, **d); print(f"episode {ep}: {len(frames)} mask frames, unchanged", flush=True); continue
    fr = np.array(frames); N = len(fr)
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    DT, REV, Kt = tt(np.stack(dts))[:, None], tt(np.stack(revs)), tt(Kall[fr])
    P0 = tt(s * np.einsum("kj,tij->tki", pts, R[fr]) + t[fr][:, None])          # (N, k, 3) camera frame
    m = P0.mean(1, keepdim=True)
    hh, ww = DT.shape[-2:]

    def cost(w, ls=None, reduce=True):
        P = torch.einsum("nij,nkj->nki", rodrigues(w), P0 - m) * (1.0 if ls is None else ls.exp()) + m
        z = P[..., 2].clamp_min(1e-3)
        u = (Kt[:, None, 0, 0] * P[..., 0] / z + Kt[:, None, 0, 2]) * a.res
        v = (Kt[:, None, 1, 1] * P[..., 1] / z + Kt[:, None, 1, 2]) * a.res
        grid = torch.stack([u / (ww - 1) * 2 - 1, v / (hh - 1) * 2 - 1], -1)[:, None]
        fwd = F.grid_sample(DT, grid, padding_mode="border", align_corners=True)[:, 0, 0].mean(1)
        rev = torch.cdist(REV, torch.stack([u, v], -1)).min(-1).values.clamp(max=a.trunc).mean(1)
        c = fwd + rev + a.w_reg * (w ** 2).sum(-1) + (0 if ls is None else a.w_scale * ls ** 2)
        return c.sum() if reduce else c

    # stage 1: independent per-frame fits from several starts
    st = np.radians(a.starts_deg)
    starts = [np.zeros(3)] + [st * e for e in np.vstack([np.eye(3), -np.eye(3)])]
    best_w, best_c = None, None
    for s0 in starts:
        w = tt(np.broadcast_to(s0, (N, 3)).copy()).requires_grad_()
        opt = torch.optim.Adam([w], lr=0.02)
        for _ in range(a.iters):
            opt.zero_grad(); cost(w).backward(); opt.step()
        with torch.no_grad():
            c = cost(w, reduce=False)
            best_w = w.detach().clone() if best_w is None else torch.where((c < best_c)[:, None], w.detach(), best_w)
            best_c = c if best_c is None else torch.minimum(c, best_c)
    # stage 2: joint pass with temporal smoothness between consecutive mask frames, plus one episode size (--scale)
    w = best_w.clone().requires_grad_()
    ls = torch.zeros((), device=dev, requires_grad=bool(a.scale))
    adj = tt(np.diff(fr) == 1)
    opt = torch.optim.Adam([w, ls] if a.scale else [w], lr=0.01)
    lim = np.log(a.max_scale)
    for _ in range(a.iters):
        opt.zero_grad()
        (cost(w, ls) + a.w_smooth * (adj * ((w[1:] - w[:-1]) ** 2).sum(-1)).sum()).backward(); opt.step()
        with torch.no_grad(): ls.clamp_(-lim, lim)
    Rw = rodrigues(w.detach()).double().cpu().numpy()
    mm = m[:, 0].double().cpu().numpy()
    k = float(ls.exp()) if a.scale else 1.0
    ious = lambda kk, Rf, tf: np.array([iou(kk * s * loc @ (Rf[j] @ R[i]).T + tf[j], faces, Kall[i], objs[j], pers[j])
                                        for j, i in enumerate(fr)])
    eye = np.broadcast_to(np.eye(3), (N, 3, 3))
    before = ious(1.0, eye, t[fr])
    if before.mean() < a.min_iou:
        np.savez(a.out / f.name, **d); rep[ep] = {"mask_frames": int(N), "iou_before": round(float(before.mean()), 3), "skipped": True}
        print(f"episode {ep}: iou {before.mean():.3f} < --min-iou, unchanged", flush=True); continue
    # the size is one number per episode: keep it only if it raises the mean IoU with the old rotations
    t_k = k * (t[fr] - mm) + mm
    base = ious(k, eye, t_k)
    if base.mean() < before.mean() + a.min_gain / 2:
        k, base, t_k = 1.0, before, t[fr]
    t_r = k * np.einsum("nij,nj->ni", Rw, t[fr] - mm) + mm
    rot = ious(k, Rw, t_r)
    keep = rot >= base + a.min_gain
    Rn, tn = R.copy(), t.copy()
    if k != 1.0:                                     # every frame scales about its own centre
        cen = s * loc.mean(0) @ R.transpose(0, 2, 1) + t
        tn = k * (t - cen) + cen
        tn[fr] = t_k
    Rn[fr[keep]] = np.einsum("nij,njk->nik", Rw[keep], R[fr[keep]]); tn[fr[keep]] = t_r[keep]
    after, kept = np.where(keep, rot, base), int(keep.sum())
    d["object_rotation"] = Rn.astype(np.asarray(d["object_rotation"]).dtype)
    d["object_translation"] = tn.astype(np.asarray(d["object_translation"]).dtype)
    d["object_scale"] = np.asarray(s * k, dtype=np.asarray(d["object_scale"]).dtype).reshape(np.shape(d["object_scale"]))
    np.savez(a.out / f.name, **d)
    ang = np.degrees(np.arccos(np.clip((np.trace(Rw, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    rep[ep] = {"mask_frames": int(N), "kept": kept, "iou_before": round(float(np.mean(before)), 3),
               "iou_after": round(float(np.mean(after)), 3), "median_deg": round(float(np.median(ang)), 1), "scale": round(k, 3)}
    print(f"episode {ep}: " + "  ".join(f"{k} {v}" for k, v in rep[ep].items()), flush=True)
json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "episodes": rep}, open(a.out / "silhouette_rot.json", "w"), indent=1)
