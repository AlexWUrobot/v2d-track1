"""Which depth source best predicts each episode's ideal camera-scale k? Per frame, a model's object depth is put on
CARI4D's person scale (times MoGe-aligned person median / model person median) and divided by our object's depth;
the episode ratio is the median over frames, k = ratio ** power, and CD-O is read off k_curve14.json.
    python3 data/t1val/depth2_eval.py data/t1val/depth2"""
import json, sys
from pathlib import Path
import numpy as np

d2 = Path(sys.argv[1])
frames, extra = json.load(open(d2 / "frames.json")), json.load(open(d2 / "depth2_out.json"))
curves = json.load(open("data/t1val/k_curve14.json"))
cd_at = lambda ep, k: float(np.interp(np.clip(k, 0.85, 1.1), curves[ep]["grid"], curves[ep]["curve"]))
eps = [e for e in frames if len(frames[e]) >= 10]
ratio = {}
for ep in eps:
    rows = [dict(r, **x) for r, x in zip(frames[ep], extra[ep])]
    z = np.array([r["z_ours"] for r in rows])
    mp = np.array([r["moge_person"] for r in rows])
    ratio.setdefault("moge", {})[ep] = np.median(np.array([r["moge_obj"] for r in rows]) / z)
    for m in ("dav2", "depthpro"):
        ratio.setdefault(m, {})[ep] = np.median(np.array([r[f"{m}_obj"] for r in rows]) * mp / np.array([r[f"{m}_person"] for r in rows]) / z)
    ratio.setdefault("mean3", {})[ep] = np.mean([ratio[m][ep] for m in ("moge", "dav2", "depthpro")])
    ratio.setdefault("dav2+pro", {})[ep] = np.mean([ratio[m][ep] for m in ("dav2", "depthpro")])
best = {ep: curves[ep]["grid"][int(np.argmin(curves[ep]["curve"]))] for ep in eps}
print("ep   ideal k | " + "  ".join(f"{m:>9s}" for m in ratio) + "   (ratios)")
for ep in eps:
    print(f"{ep:>3s}   {best[ep]:.3f}   | " + "  ".join(f"{ratio[m][ep]:9.3f}" for m in ratio))
print(f"\nCD-O over {len(eps)} episodes: k=1 {np.mean([cd_at(e, 1) for e in eps]):.2f}, ideal {np.mean([min(curves[e]['curve']) for e in eps]):.2f}")
for m in ratio:
    for p in (0.5, 0.75, 1.0):
        cds = [cd_at(e, ratio[m][e] ** p) for e in eps]
        print(f"  {m:9s} k = ratio^{p:<4}  CD-O {np.mean(cds):6.2f}   per ep " + " ".join(f"{c:5.1f}" for c in cds))
