"""Quick CD-H / CD-O (every 3rd scored frame, official first-frame Sim3) for several prediction folders on the 14 episodes.
    python data/t1val/quick_eval.py <pred dir> [<pred dir> ...]"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device="cuda")
gts = {}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"][::3]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    gts[ep] = (fr, T(tgt["mhr_vertices"]), T(tgt["object_surface_points"]))
for pdir in sys.argv[1:]:
    H, O = [], []
    for ep in eps:
        fr, Ag, Og = gts[ep]
        prd, _ = tv.episode_arrays(ms, bm, body, Path(pdir) / f"episode_{ep:06d}.npz", fr, ep)
        Ap, Op = T(prd["mhr_vertices"]), T(prd["object_surface_points"])
        n = len(fr)
        s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
        a = lambda X: tv.sim3_apply(X, s0.expand(n), R0.expand(n, 3, 3), t0.expand(n, 3))
        H.append(tv.chamfer_series(a(Ap), Ag).mean().item() * 100)
        O.append(tv.chamfer_series(a(Op), Og).mean().item() * 100)
    print(f"{pdir}: CD-H {np.mean(H):.3f}  CD-O {np.mean(O):.3f}  | H " + " ".join(f"{h:.1f}" for h in H) + "  | O " + " ".join(f"{o:.1f}" for o in O), flush=True)
