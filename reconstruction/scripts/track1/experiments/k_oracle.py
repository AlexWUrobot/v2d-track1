"""CD-O as the object is scaled about the camera by k (image unchanged); the human is untouched."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
for ep in (0, 5, 7):
    g, p = Path(f"data/t1val/gt/episode_{ep:06d}.npz"), Path(f"data/t1val/runA/submission_episodes/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"][::3]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    prd, _ = tv.episode_arrays(ms, bm, body, p, fr, ep)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    Ap, Ag, Op, Og = (T(x) for x in (prd["mhr_vertices"], tgt["mhr_vertices"], prd["object_surface_points"], tgt["object_surface_points"]))
    s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
    n = len(fr)
    row = []
    for k in np.arange(0.92, 1.031, 0.01):
        O = tv.sim3_apply(k * Op, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3))
        row.append(f"k={k:.2f}:{tv.chamfer_series(O, Og).mean().item()*100:5.1f}")
    print(f"ep {ep} CD-O " + "  ".join(row), flush=True)
