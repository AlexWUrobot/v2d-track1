"""Root and object position errors split into camera depth (along the ray) and sideways, in the prediction's
camera frame, plus how they evolve over the episode. Run in v2d_cari4d from reconstruction/."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts/track1")
import tier1_validation as tv

ms, budget_mesh = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"))
work, pred = Path("data/t1val"), Path(sys.argv[1])
for ep in (0, 5, 7):
    g, p = work / f"gt/episode_{ep:06d}.npz", pred / f"episode_{ep:06d}.npz"
    frames = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, budget_mesh, body, g, frames, ep)
    prd, psc = tv.episode_arrays(ms, budget_mesh, body, p, frames, ep)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    Ap, Ag = T(prd["mhr_vertices"]), T(tgt["mhr_vertices"])
    s0, R0, t0 = tv.sim3_batch(Ap[:1], Ag[:1])
    # error vectors in the aligned (true) world, mapped back into our camera frame: x_cam = ((x - t0) @ R0^T) / s0
    back = lambda v: (v @ R0[0].T) / s0.item()
    root_p = Ap.mean(1)
    root_err = back(Ag.mean(1) - tv.sim3_apply(Ap, s0.expand(len(Ap)), R0.expand(len(Ap), 3, 3), t0.expand(len(Ap), 3)).mean(1))
    Op, Og = T(prd["object_surface_points"]), T(tgt["object_surface_points"])
    obj_err = back(Og.mean(1) - tv.sim3_apply(Op, s0.expand(len(Op)), R0.expand(len(Op), 3, 3), t0.expand(len(Op), 3)).mean(1))
    for name, err, pos in (("root", root_err, root_p), ("object", obj_err, Op.mean(1))):
        ray = pos / pos.norm(dim=-1, keepdim=True)                    # camera at the origin of our frame
        along = (err * ray).sum(-1)
        side = (err - along[:, None] * ray).norm(dim=-1)
        q = np.array_split(np.arange(len(err)), 4)
        print(f"ep {ep} {name:6s}: |err| {err.norm(dim=-1).mean()*100:5.1f} cm  depth {along.abs().mean()*100:5.1f}"
              f" (signed {along.mean()*100:+5.1f})  side {side.mean()*100:5.1f}  depth(m) {pos[:, 2].mean():.2f}"
              f"  |err| by quarter " + " ".join(f"{err[i].norm(dim=-1).mean()*100:5.1f}" for i in q))
    # relative to the body: object minus root error
    rel = obj_err - root_err
    print(f"ep {ep} obj-vs-root error {rel.norm(dim=-1).mean()*100:5.1f} cm; object scale {psc['scale']:.3f}")
