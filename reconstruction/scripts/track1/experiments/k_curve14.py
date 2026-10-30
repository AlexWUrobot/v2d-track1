"""CD-O on 14 episodes as the object is scaled about the camera by k: k=1, the best k on a grid, and k = 1 / true size ratio."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
dec = json.load(open("data/t1val/decompose_all_base.json"))["episodes"]
out = {}
for ep in sorted(int(e) for e in dec):
    g, p = Path(f"data/t1val/gt/episode_{ep:06d}.npz"), Path(f"data/t1val/variants/all_base/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"][::3]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    prd, _ = tv.episode_arrays(ms, bm, body, p, fr, ep)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device="cuda")
    Ap, Ag, Op, Og = (T(x) for x in (prd["mhr_vertices"], tgt["mhr_vertices"], prd["object_surface_points"], tgt["object_surface_points"]))
    s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
    n = len(fr)
    cd = lambda k: tv.chamfer_series(tv.sim3_apply(k * Op, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3)), Og).mean().item() * 100
    grid = np.round(np.arange(0.85, 1.1001, 0.005), 3)
    vals = [cd(k) for k in grid]
    kb = float(grid[int(np.argmin(vals))])
    ks = 1.0 / dec[str(ep)]["obj_size_ratio"]
    out[ep] = {"grid": grid.tolist(), "curve": vals, "cd_k1": cd(1.0), "k_best": kb, "cd_best": min(vals), "k_size": ks, "cd_size": cd(ks)}
    print(f"ep {ep:2d}: k=1 {out[ep]['cd_k1']:5.2f}  best k {kb:.3f} -> {min(vals):5.2f}  k=1/size {ks:.3f} -> {out[ep]['cd_size']:5.2f}", flush=True)
m = lambda key: np.mean([v[key] for v in out.values()])
print(f"MEAN: k=1 {m('cd_k1'):.2f}  best {m('cd_best'):.2f}  1/size {m('cd_size'):.2f}")
json.dump(out, open("data/t1val/k_curve14.json", "w"), indent=1)
