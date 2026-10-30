"""Per frame: CARI4D aligned depth inside the person mask over our body's rendered depth (point z-buffer on 8 px
cells), vs the true root depth error along the ray (relative to the alignment frame)."""
import json, sys
from pathlib import Path
import cv2, h5py, numpy as np, torch
sys.path.insert(0, "scripts/track1")
sys.path.insert(0, "/workspace/v2d_cari4d/lib/cari4d")
from prep.mhr_depth_h5 import decode_depth_png_uint16
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
CELL = 8
for ep in (0, 5, 7):
    W = Path(f"data/t1val/runA/ep{ep:03d}")
    seq = f"episode_{ep:06d}"
    C = W / "cari4d" / seq
    K = np.array(json.load(open(C / "export" / seq / "wild_export.json"))["intrinsics"])
    h5 = h5py.File(C / "depth/moge2/aligned.h5", "r")
    dep = h5["aligned"][next(iter(h5["aligned"].keys()))]
    g, p = Path(f"data/t1val/gt/{seq}.npz"), Path(f"data/t1val/runA/submission_episodes/{seq}.npz")
    fr = np.load(g)["scored_frames"][::4]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    d = np.load(p)
    params = np.concatenate([d["pose"][fr], np.broadcast_to(d["scales"], (len(fr), 68))], 1)
    verts, _ = body(params, d["shape"])                                     # our camera frame, metres
    Ap = verts[:, body.roles["alignment"]]
    TT = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    s0, R0, t0 = tv.sim3_batch(TT(Ap[:1]), TT(tgt["mhr_vertices"][:1]))
    n = len(fr)
    al = tv.sim3_apply(TT(Ap), s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3)).mean(1)
    err = ((TT(tgt["mhr_vertices"]).mean(1) - al) @ R0[0].T / s0.item()).numpy()
    root = Ap.mean(1)
    ray = root / np.linalg.norm(root, axis=1, keepdims=True)
    err_ray = (err * ray).sum(1)
    ratios = np.full(n, np.nan)
    for i, f in enumerate(fr):
        D = decode_depth_png_uint16(np.asarray(dep[f])).astype(np.float32) / 1000.0
        H, Wd = D.shape
        m = cv2.imread(str(W / "sam2_masks/0" / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        o = cv2.imread(str(W / "sam2_masks/1" / f"{f:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if o is not None:
            m &= ~(o > 0)
        if m.shape != D.shape:
            m = cv2.resize(m.astype(np.uint8), (Wd, H), interpolation=cv2.INTER_NEAREST) > 0
        sx, sy = Wd / (2 * K[0, 2]), H / (2 * K[1, 2])
        v = verts[i]
        u = (K[0, 0] * v[:, 0] / v[:, 2] + K[0, 2]) * sx
        w = (K[1, 1] * v[:, 1] / v[:, 2] + K[1, 2]) * sy
        cu, cw = (u // CELL).astype(int), (w // CELL).astype(int)
        ok = (cu >= 0) & (cw >= 0) & (cu < Wd // CELL) & (cw < H // CELL)
        zb = np.full((H // CELL, Wd // CELL), np.inf)
        np.minimum.at(zb, (cw[ok], cu[ok]), v[ok, 2])
        mc = m[:H // CELL * CELL, :Wd // CELL * CELL].reshape(H // CELL, CELL, Wd // CELL, CELL).mean((1, 3)) > 0.8
        Dc = np.median(D[:H // CELL * CELL, :Wd // CELL * CELL].reshape(H // CELL, CELL, Wd // CELL, CELL), axis=(1, 3))
        both = mc & np.isfinite(zb) & (Dc > 0.1)
        if both.sum() >= 30:
            ratios[i] = np.median(Dc[both] / zb[both])
    np.savez(f"data/t1val/person_depth_ep{ep}.npz", frames=fr, ratios=ratios, err_ray=err_ray, root=root)
    ok = np.isfinite(ratios)
    pred_err = (ratios - ratios[ok][0]) * np.linalg.norm(root, axis=1)       # depth shift the ratio implies, rel. frame 0
    c = np.corrcoef(pred_err[ok], (err_ray - err_ray[0])[ok])[0, 1]
    resid = (err_ray - err_ray[0])[ok] - pred_err[ok]
    print(f"ep {ep}: frames {ok.sum()}/{n}  ratio median {np.nanmedian(ratios):.3f} sd {np.nanstd(ratios):.3f}  "
          f"true depth err sd {err_ray[ok].std()*100:.1f} cm  implied sd {pred_err[ok].std()*100:.1f} cm  corr {c:+.2f}  "
          f"|err| {np.abs(err_ray - err_ray[0])[ok].mean()*100:.1f} -> {np.abs(resid).mean()*100:.1f} cm", flush=True)
