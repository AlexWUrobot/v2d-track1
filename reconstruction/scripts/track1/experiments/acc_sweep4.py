"""ACC round 4 on the 14 validation episodes (kit ACC code, official first-frame alignment).
ACC-H: a running median over the root (or the whole pose) before the Gaussian, to remove single-frame glitches
(root rotation jumps up to 0.64 rad) that the Gaussian only spreads out; ACC-O: wider depth/side sigma grid,
median prefilter, and a per-episode side sigma scaled by the track's own jitter.
    python data/t1val/acc_sweep4.py <pred dir>      (v2d_cari4d, GPU, from reconstruction/)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device="cuda")
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
sm = lambda x, s: x if s <= 0 else gaussian_filter1d(x, s, axis=0, mode="nearest")
med = lambda x, k: x if k <= 1 else median_filter(x, size=(k,) + (1,) * (x.ndim - 1), mode="nearest")
pdir = Path(sys.argv[1])

# (name, root-median k, whole-pose median k, sigma root t, sigma root r, sigma rest)
HV = [("v11 6/4/4", 0, 0, 6, 4, 4), ("rootmed5", 5, 0, 6, 4, 4), ("rootmed9", 9, 0, 6, 4, 4), ("rootmed15", 15, 0, 6, 4, 4),
      ("allmed5", 0, 5, 6, 4, 4), ("allmed9", 0, 9, 6, 4, 4), ("rootmed9 8/5/4", 9, 0, 8, 5, 4), ("rootmed9 6/4/5", 9, 0, 6, 4, 5),
      ("allmed5 6/4/5", 0, 5, 6, 4, 5)]
# (name, median k, sigma depth, sigma side, adaptive)
OV = [("v11 20/8", 0, 20, 8, False)] + [(f"g {d}/{s}", 0, d, s, False) for d in (20, 30, 45) for s in (6, 10, 12) ] + \
     [("med5 20/8", 5, 20, 8, False), ("med9 20/8", 9, 20, 8, False), ("med9 30/10", 9, 30, 10, False),
      ("adapt 20/x", 0, 20, 8, True), ("adapt 30/x", 0, 30, 8, True)]
H = {v[0]: [] for v in HV}
O = {v[0]: [] for v in OV}
jit = {}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    d = np.load(pdir / f"episode_{ep:06d}.npz")
    pose = np.unwrap(np.asarray(d["pose"], float), axis=0)
    tj = ms._select_body_joints(tgt["mhr_joints"], None)
    parts = list(ms.stretches(fr))
    acc = lambda a, b: float(np.mean(np.concatenate([ms.acceleration_error_per_frame(a[q], b[q]) for q in parts])) * 100)
    tr0 = None
    for name, kr, ka, st, sr, sb in HV:
        p = med(pose, ka)
        if kr:
            p[:, 0:6] = med(p[:, 0:6], kr)
        q = p.copy()
        q[:, 0:3], q[:, 3:6], q[:, 6:] = sm(p[:, 0:3], st), sm(p[:, 3:6], sr), sm(p[:, 6:], sb)
        q = q[fr]
        V, J = body(np.concatenate([q, np.broadcast_to(d["scales"], (len(q), 68))], 1), d["shape"])
        tr = ms.fit_similarity_transform(V[0, body.roles["alignment"]], tgt["mhr_vertices"][0])
        tr0 = tr if tr0 is None else tr0
        H[name].append(acc(ms._select_body_joints(ms.apply_similarity_transform(J[:, list(ms.MHR_TABLE3_BODY_JOINT_INDICES)], tr), None), tj))
    tt = np.asarray(d["object_translation"], float)
    ray = sm(tt, 24); ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    depth = (tt * ray).sum(1, keepdims=True)
    side = tt - depth * ray
    j = float(np.median(np.linalg.norm(side[:-2] - 2 * side[1:-1] + side[2:], axis=1)))   # raw sideways jitter, m/frame^2
    jit[ep] = j
    for name, k, sd, ss, adapt in OV:
        dd, s2 = med(depth, k), med(side, k)
        if adapt:                                    # more smoothing for jittery tracks: sigma 8 at the median jitter
            ss = float(np.clip(8 * (j / 0.0045) ** 0.5, 4, 16))
        pt = sm(dd, sd) * ray + sm(s2, ss)
        O[name].append(acc(ms.apply_similarity_transform(pt[fr], tr0), tgt["object_translation"]))
    print(f"ep {ep} done, side jitter {j*1000:.2f} mm/f^2", flush=True)
for title, R in (("ACC-H", H), ("ACC-O", O)):
    base = np.array(next(iter(R.values())))
    print(title)
    for name in sorted(R, key=lambda c: np.mean(R[c])):
        v = np.array(R[name])
        print(f"  {name:16s} {v.mean():.5f}  ({(v.mean()/base.mean()-1)*100:+.2f}%)  better on {int((v < base - 1e-6).sum())}/14")
json.dump({"H": H, "O": O, "jitter": jit}, open(f"data/t1val/acc_sweep4_{pdir.name}.json", "w"))
