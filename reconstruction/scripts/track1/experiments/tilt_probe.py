"""How much of the first-frame alignment loss is body tilt (vs heading)? Per episode: R0 = official first-frame
Sim3 rotation, Rg = best single Sim3 over all frames. Split R0->Rg into a swing about horizontal axes (tilt) and a
twist about the true up axis (yaw); score CD-H/CD-O with the official transform corrected by the tilt only, the
yaw only, and both. Also: tilt of OUR camera-frame gravity estimate (median body up over frames) after alignment.
    python data/t1val/tilt_probe.py <pred dir>   (v2d_cari4d, from reconstruction/)"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
pred = Path(sys.argv[1])
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
def axis_rot(a, b):  # smallest rotation taking unit a to unit b (row-vector convention: a @ R = b)
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    M = np.eye(3) + K + K @ K / (1 + c)
    return M.T
rows = {}
for ep in eps:
    g, p = Path(f"data/t1val/gt/episode_{ep:06d}.npz"), pred / f"episode_{ep:06d}.npz"
    if not p.exists(): continue
    fr = np.load(g)["scored_frames"]
    tg, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    tp, _ = tv.episode_arrays(ms, bm, body, p, fr, ep)
    Ap, Ag = T(tp["mhr_vertices"]), T(tg["mhr_vertices"])
    Hp, Hg, Op, Og = T(tp["human_surface_points"]), T(tg["human_surface_points"]), T(tp["object_surface_points"]), T(tg["object_surface_points"])
    n = len(fr)
    s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
    sg, Rg, tg_ = tv.sim3_batch(Ap.reshape(1, -1, 3), Ag.reshape(1, -1, 3))
    # true up: the world axis along which the per-frame lowest body point is most constant
    lo = Hg.numpy().min(1); hi = Hg.numpy().max(1)
    ext = (hi - lo).mean(0)
    up_axis = int(np.argmax(ext))
    up = np.zeros(3); up[up_axis] = 1.0
    if (Hg.numpy()[:, :, up_axis].mean() - lo[:, up_axis].mean()) < 0: up = -up   # body centre above feet
    # rotation that the official transform gets wrong: world-space delta D with  x@R0@D ~ x@Rg
    D = (R0[0].T @ Rg[0]).numpy()
    up_err = up @ D                                           # where 'up' goes under the correction
    Dtilt = axis_rot(up, up_err / np.linalg.norm(up_err))     # swing part
    Dyaw = D @ np.linalg.inv(Dtilt)
    tilt_deg = np.degrees(np.arccos(np.clip(up @ up_err / np.linalg.norm(up_err), -1, 1)))
    yaw_deg = np.degrees(np.arccos(np.clip((np.trace(Dyaw) - 1) / 2, -1, 1)))
    def score(Dw):
        # rotate the aligned prediction about the aligned frame-0 body centre by Dw
        Ha = tv.sim3_apply(Hp, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3))
        Oa = tv.sim3_apply(Op, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3))
        c = tv.sim3_apply(Ap[:1], s0, R0, t0).mean(1)       # (1,3)
        Dt = T(Dw)
        f = lambda x: (x - c) @ Dt + c
        return tv.chamfer_series(f(Ha), Hg).mean().item() * 100, tv.chamfer_series(f(Oa), Og).mean().item() * 100
    r = {"tilt_deg": tilt_deg, "yaw_deg": yaw_deg, "up_axis": up_axis}
    for k, Dw in (("off", np.eye(3)), ("tilt", Dtilt), ("yaw", Dyaw), ("both", D)):
        r[f"cdh_{k}"], r[f"cdo_{k}"] = score(Dw)
    rows[ep] = r
    print(ep, " ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
keys = next(iter(rows.values())).keys()
print("MEAN", " ".join(f"{k} {np.mean([r[k] for r in rows.values()]):.2f}" for k in keys))
json.dump(rows, open("data/t1val/tilt_probe.json", "w"), indent=1)
