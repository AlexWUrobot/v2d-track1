"""The scorer aligns the whole episode on the first scored frame's body. That frame is ~1/500 of the CD, so its
body can be chosen for alignment alone. (1) how far frame 0's pose error is from the clip's average error;
(2) CD-H/CD-O (every 3rd scored frame) when only the alignment frame's pose is replaced by a heavily smoothed one.
Base: converter output + human sigma 4 (as v4, the best CD-H). Run in v2d_cari4d from reconstruction/."""
import sys
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv

ms, bm = tv.kit_modules(Path("/k"))
dev = "cuda"
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device=dev)
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
pred = Path(sys.argv[1] if len(sys.argv) > 1 else "data/t1val/variants/all_base")
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)
sm = lambda x, s: gaussian_filter1d(x, s, axis=0, mode="nearest") if s else x


def angle(Ra, Rb):
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def mean_rot(R):
    u, _, vh = torch.linalg.svd(R.sum(0))
    d = torch.sign(torch.linalg.det(u @ vh))
    return u @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ vh


VARIANTS = [("base", None, 0)] + [(f"{part}_s{s}", part, s) for part in ("rot", "root", "rot+root", "all")
                                   for s in (8, 16, 32, 64)]
res = {v[0]: ([], []) for v in VARIANTS}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    prd, psc = tv.episode_arrays(ms, bm, body, pred / f"episode_{ep:06d}.npz", fr, ep)
    d = np.load(pred / f"episode_{ep:06d}.npz")
    pose = sm(np.unwrap(np.asarray(d["pose"], float), axis=0), 4)
    params = np.concatenate([pose[fr], np.broadcast_to(d["scales"], (len(fr), 68))], 1)
    verts, _ = body(params, d["shape"])
    al, bd = body.roles["alignment"], body.roles["body"]
    Ap, Ag, Hg = T(verts[:, al]), T(tgt["mhr_vertices"]), T(tgt["human_surface_points"])
    Hp, Op, Og = T(verts[:, bd]), T(prd["object_surface_points"]), T(tgt["object_surface_points"])
    # (1) per-frame pose error as a rotation, against the clip's mean
    _, Rf, _ = tv.sim3_batch(Ap, Ag)
    Rbar = mean_rot(Rf)
    dv = angle(Rf, Rbar.expand_as(Rf))
    rv = torch.stack([(Rbar.T @ R) for R in Rf])
    # rotation vector of each frame's error, in the prediction camera frame (rows are dst ~ src @ R)
    from scipy.spatial.transform import Rotation
    vec = Rotation.from_matrix(rv.cpu().numpy()).as_rotvec() * 180 / np.pi
    ac = [np.mean([np.corrcoef(vec[:-k, i], vec[k:, i])[0, 1] for i in range(3)]) for k in (5, 30, 90)]
    print(f"ep {ep:2d}: frame-0 dev {dv[0]:4.1f} deg, mean dev {dv.mean():4.1f}, frame-0 err axis(x,y,z deg) "
          f"{vec[0, 0]:+5.1f} {vec[0, 1]:+5.1f} {vec[0, 2]:+5.1f}  autocorr lag5/30/90 {ac[0]:.2f}/{ac[1]:.2f}/{ac[2]:.2f}",
          flush=True)
    n = len(fr)
    keep = np.arange(0, n, 3)
    for name, part, s in VARIANTS:
        p0 = pose[fr[0]].copy()
        if part:
            sl = {"rot": [slice(3, 6)], "root": [slice(0, 3)], "rot+root": [slice(0, 6)], "all": [slice(0, None)]}[part]
            heavy = sm(np.unwrap(np.asarray(d["pose"], float), axis=0), s)[fr[0]]
            for c in sl:
                p0[c] = heavy[c]
        v0, _ = body(np.concatenate([p0, d["scales"]])[None], d["shape"])
        s0, R0, t0 = tv.sim3_batch(T(v0[:, al]), Ag[:1])
        a = lambda X: tv.sim3_apply(X, s0.expand(len(X)), R0.expand(len(X), 3, 3), t0.expand(len(X), 3))
        Hpk = Hp[keep].clone()
        Hpk[0] = T(v0[0, bd])
        res[name][0].append(tv.chamfer_series(a(Hpk), Hg[keep]).mean().item() * 100)
        res[name][1].append(tv.chamfer_series(a(Op[keep]), Og[keep]).mean().item() * 100)
for name, (H, O) in res.items():
    print(f"{name:12s} CD-H {np.mean(H):6.3f}  CD-O {np.mean(O):6.3f} | H " + " ".join(f"{h:4.1f}" for h in H), flush=True)
