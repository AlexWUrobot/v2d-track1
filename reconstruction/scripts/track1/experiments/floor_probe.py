"""Does a foot-on-floor residual predict the root depth error? Per frame: lowest body point along the episode's
'down' axis, its height over the floor (median), and the depth shift along the root ray that would put it on the
floor; compared with the true root error along the ray (camera frame)."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
pred = Path(sys.argv[1])
for ep in (0, 5, 7):
    g, p = Path(f"data/t1val/gt/episode_{ep:06d}.npz"), pred / f"episode_{ep:06d}.npz"
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    prd, _ = tv.episode_arrays(ms, bm, body, p, fr, ep)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    Ap, Ag, Hp = T(prd["mhr_vertices"]), T(tgt["mhr_vertices"]), T(prd["human_surface_points"])
    n = len(fr)
    s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
    aligned = tv.sim3_apply(Ap, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3)).mean(1)
    err = ((Ag.mean(1) - aligned) @ R0[0].T / s0.item()).numpy()          # true minus ours, our camera frame
    root = Ap.mean(1).numpy()
    ray = root / np.linalg.norm(root, axis=1, keepdims=True)
    err_ray = (err * ray).sum(1)
    H = Hp.numpy()
    # down: camera +y is image-down; refine with the body's own axis (head is the highest point)
    up = H[:, H[0, :, 1].argmin()] - root                                 # a top-of-head vertex minus root
    down = -up.mean(0); down /= np.linalg.norm(down)
    low = (H @ down).max(1)                                               # lowest point's height along down
    h = low - np.median(low)                                              # > 0: below the floor
    dz = -h / (ray @ down)                                                # move along the ray to cancel it
    c = np.corrcoef(dz, err_ray)[0, 1]
    # relative to frame 0 (the alignment frame fixes frame 0's error)
    c0 = np.corrcoef(dz - dz[0], err_ray - err_ray[0])[0, 1]
    print(f"ep {ep}: down.ray {np.mean(ray @ down):+.2f}  foot-height sd {h.std()*100:4.1f} cm  depth err sd {err_ray.std()*100:4.1f} cm"
          f"  pred dz sd {dz.std()*100:5.1f} cm  corr {c:+.2f}  corr(rel frame0) {c0:+.2f}", flush=True)
