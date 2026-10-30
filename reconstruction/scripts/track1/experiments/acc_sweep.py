"""ACC-H / ACC-O (the kit's own acceleration code, first-frame Sim3) on the 14 validation episodes as the
human pose and the object translation get Gaussian smoothing of increasing sigma.
    python data/t1val/acc_sweep.py <pred dir>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device="cuda")
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
SH = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32]
SO = [0, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48]
sm = lambda x, s: x if s <= 0 else gaussian_filter1d(x, s, axis=0, mode="nearest")
pdir = Path(sys.argv[1])
res = {"h": {s: [] for s in SH}, "o": {s: [] for s in SO}}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    d = np.load(pdir / f"episode_{ep:06d}.npz")
    pose = np.unwrap(np.asarray(d["pose"], float), axis=0)
    tj = ms._select_body_joints(tgt["mhr_joints"], None)
    parts = list(ms.stretches(fr))
    for s in SH:
        p = sm(pose, s)[fr]
        V, J = body(np.concatenate([p, np.broadcast_to(d["scales"], (len(p), 68))], 1), d["shape"])
        A = V[:, body.roles["alignment"]]
        tr = ms.fit_similarity_transform(A[0], tgt["mhr_vertices"][0])
        pj = ms._select_body_joints(ms.apply_similarity_transform(J[:, list(ms.MHR_TABLE3_BODY_JOINT_INDICES)], tr), None)
        res["h"][s].append(float(np.mean(np.concatenate([ms.acceleration_error_per_frame(pj[q], tj[q]) for q in parts])) * 100))
        if s == 8:
            tr8 = tr                                    # object ACC uses the shipped human smoothing (sigma 8)
    tt = np.asarray(d["object_translation"], float)
    for s in SO:
        pt = ms.apply_similarity_transform(sm(tt, s)[fr], tr8)
        res["o"][s].append(float(np.mean(np.concatenate([ms.acceleration_error_per_frame(pt[q], tgt["object_translation"][q]) for q in parts])) * 100))
    print(f"ep {ep:2d}: H " + " ".join(f"{s}:{res['h'][s][-1]:.3f}" for s in SH) + " | O " + " ".join(f"{s}:{res['o'][s][-1]:.3f}" for s in SO), flush=True)
print("MEAN H " + "  ".join(f"s{s}: {np.mean(res['h'][s]):.4f}" for s in SH))
print("MEAN O " + "  ".join(f"s{s}: {np.mean(res['o'][s]):.4f}" for s in SO))
json.dump({k: {str(s): v for s, v in r.items()} for k, r in res.items()}, open(f"data/t1val/acc_sweep_{pdir.name}.json", "w"))
