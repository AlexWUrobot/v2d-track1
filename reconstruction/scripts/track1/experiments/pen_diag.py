"""Penetration before/after clearance: frames with any hand vertex inside and max depth, for the 256-per-hand subset and all hand vertices."""
import sys
from pathlib import Path
import numpy as np, torch, trimesh
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
from object_hand_clearance import winding_inside, hand_vertices, wrists_of
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device="cuda")
allh = hand_vertices(body, set(wrists_of(body)))
sub = np.concatenate([body.roles["left_hand"], body.roles["right_hand"]])
rest, _ = body(np.zeros((1, 204)), np.zeros(45))
print("subset in all-hand set:", np.isin(sub, allh).mean(), " all-hand extent along arm (m):", np.ptp(rest[0, allh, 0]).round(3))
for ep in (0,):
    for v in ("all_cs_clear32",):
        npz = Path(f"data/t1val/variants/{v}/episode_{ep:06d}.npz"); d = np.load(npz)
        mv, mf = bm(Path(str(npz).replace(".npz", "_object.glb")), 4096, 4096)
        mf = ms._mesh_faces(np.asarray(mf, float), len(mv)); tm = trimesh.Trimesh(mv, mf, process=False)
        tri = torch.as_tensor(mv[mf], dtype=torch.float64, device="cuda")
        T = len(d["pose"]); fr = np.arange(0, T, 5)
        V, _ = body(np.concatenate([d["pose"][fr], np.broadcast_to(d["scales"], (len(fr), 68))], 1), d["shape"])
        R, t, s = d["object_rotation"][fr], d["object_translation"][fr], float(d["object_scale"])
        for name, idx in (("subset", sub), ("all", allh)):
            hit, dmax, pen = 0, 0.0, []
            for i in range(len(fr)):
                loc = (V[i, idx] - t[i]) @ R[i] / s
                ins = winding_inside(torch.as_tensor(loc, device="cuda"), tri).cpu().numpy()
                dep = np.zeros(len(idx))
                if ins.any():
                    dep[ins] = trimesh.proximity.closest_point(tm, loc[ins])[1] * s
                    hit += 1; dmax = max(dmax, dep.max())
                pen.append(dep.mean() * 100)
            print(f"ep {ep} {v:13s} {name:6s}: frames hit {hit}/{len(fr)}, max depth {dmax*100:5.2f} cm, PEN {np.mean(pen):.4f} cm", flush=True)
