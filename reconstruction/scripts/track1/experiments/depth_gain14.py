"""Is our person's depth change over time exaggerated or damped? Fit true depth change = beta * predicted depth change
(both along the camera ray, in our camera frame) per episode, then score CD-H when every frame's person is scaled
about the camera to depth d0 + beta * (d - d0) (image unchanged)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
betas_grid = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
res = {}
for ep in eps:
    g, p = Path(f"data/t1val/gt/episode_{ep:06d}.npz"), Path(f"data/t1val/variants/all_base/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"][::3]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    prd, _ = tv.episode_arrays(ms, bm, body, p, fr, ep)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device="cuda")
    Ap, Ag, Op, Og = (T(x) for x in (prd["mhr_vertices"], tgt["mhr_vertices"], prd["object_surface_points"], tgt["object_surface_points"]))
    n = len(fr)
    s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
    back = lambda v: ((v - t0) @ R0[0].T) / s0.item()           # true world -> our camera frame
    rp, rg = Ap.mean(1), back(Ag).mean(1)
    dp, dg = rp.norm(dim=-1), rg.norm(dim=-1)
    x, y = (dp - dp[0]).cpu().numpy(), (dg - dg[0]).cpu().numpy()
    beta = float((x * y).sum() / max((x * x).sum(), 1e-9))
    row = {"beta": beta, "depth_range_cm": float((dp.max() - dp.min()) * 100), "err_cm": float(np.abs(x - y).mean() * 100)}
    for b in betas_grid:
        k = (dp[0] + b * (dp - dp[0])) / dp                        # per-frame scale about the camera
        A = tv.sim3_apply(k[:, None, None] * Ap, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3))
        O = tv.sim3_apply(k[:, None, None] * Op, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3))
        row[f"cdh_b{b}"] = tv.chamfer_series(A, Ag).mean().item() * 100
        row[f"cdo_b{b}"] = tv.chamfer_series(O, Og).mean().item() * 100
    res[ep] = row
    print(f"ep {ep:2d}: beta {beta:5.2f}  depth range {row['depth_range_cm']:5.1f} cm  drift err {row['err_cm']:5.1f}  "
          + " ".join(f"b{b}: H {row[f'cdh_b{b}']:5.2f} O {row[f'cdo_b{b}']:5.2f}" for b in betas_grid), flush=True)
for b in betas_grid:
    print(f"MEAN b={b}: CD-H {np.mean([r[f'cdh_b{b}'] for r in res.values()]):.3f}  CD-O {np.mean([r[f'cdo_b{b}'] for r in res.values()]):.3f}")
json.dump(res, open("data/t1val/depth_gain14.json", "w"), indent=1)
