"""ACC-H with separate Gaussian sigmas for root translation (pose 0:3), root rotation (3:6) and the rest; ACC-O with
separate sigmas for the object's depth along the camera ray and its sideways motion. 14 validation episodes.
    python data/t1val/acc_sweep2.py <pred dir>"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device="cuda")
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
HT, HR, HB = [6, 12, 24, 48], [4, 6, 10, 16], [4, 6, 8]
OD, OS = [8, 12, 20, 32, 48], [6, 8, 10, 14]
sm = lambda x, s: x if s <= 0 else gaussian_filter1d(x, s, axis=0, mode="nearest")
pdir = Path(sys.argv[1])
H = {c: [] for c in itertools.product(HT, HR, HB)}
O = {c: [] for c in itertools.product(OD, OS)}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    d = np.load(pdir / f"episode_{ep:06d}.npz")
    pose = np.unwrap(np.asarray(d["pose"], float), axis=0)
    tj = ms._select_body_joints(tgt["mhr_joints"], None)
    parts = list(ms.stretches(fr))
    acc = lambda a, b: float(np.mean(np.concatenate([ms.acceleration_error_per_frame(a[q], b[q]) for q in parts])) * 100)
    for c in H:
        p = pose.copy()
        p[:, 0:3], p[:, 3:6], p[:, 6:] = sm(pose[:, 0:3], c[0]), sm(pose[:, 3:6], c[1]), sm(pose[:, 6:], c[2])
        p = p[fr]
        V, J = body(np.concatenate([p, np.broadcast_to(d["scales"], (len(p), 68))], 1), d["shape"])
        tr = ms.fit_similarity_transform(V[0, body.roles["alignment"]], tgt["mhr_vertices"][0])
        if c == (6, 6, 6):
            tr6 = tr
        H[c].append(acc(ms._select_body_joints(ms.apply_similarity_transform(J[:, list(ms.MHR_TABLE3_BODY_JOINT_INDICES)], tr), None), tj))
    tt = np.asarray(d["object_translation"], float)
    ray = sm(tt, 24); ray /= np.linalg.norm(ray, axis=1, keepdims=True)    # slowly varying viewing direction
    depth = (tt * ray).sum(1, keepdims=True)
    side = tt - depth * ray
    for c in O:
        pt = sm(depth, c[0]) * ray + sm(side, c[1])
        O[c].append(acc(ms.apply_similarity_transform(pt[fr], tr6), tgt["object_translation"]))
    print(f"ep {ep} done", flush=True)
for name, R in (("H (root t, root r, body)", H), ("O (depth, side)", O)):
    ranked = sorted(R, key=lambda c: np.mean(R[c]))
    print(name + ": " + "  ".join(f"{c}: {np.mean(R[c]):.4f}" for c in ranked[:8]))
json.dump({"H": {str(c): v for c, v in H.items()}, "O": {str(c): v for c, v in O.items()}}, open(f"data/t1val/acc_sweep2_{pdir.name}.json", "w"))
