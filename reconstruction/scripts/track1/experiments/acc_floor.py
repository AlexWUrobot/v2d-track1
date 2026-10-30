"""How low can ACC go? ACC of the ground truth itself after Gaussian smoothing (perfect low frequencies, no
high-frequency detail) and of a frozen prediction, against our v11 settings. 14 validation episodes."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device="cuda")
eps = [0, 1, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 18, 22]
sm = lambda x, s: x if s <= 0 else gaussian_filter1d(x, s, axis=0, mode="nearest")
SIG = [1, 2, 3, 5, 8, 1000]
H, O = {s: [] for s in SIG}, {s: [] for s in SIG}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    parts = list(ms.stretches(fr))
    acc = lambda a, b: float(np.mean(np.concatenate([ms.acceleration_error_per_frame(a[q], b[q]) for q in parts])) * 100)
    tj = ms._select_body_joints(tgt["mhr_joints"], None)
    to = np.asarray(tgt["object_translation"])
    for s in SIG:
        H[s].append(acc(np.concatenate([sm(tj[q], s) for q in parts]), tj))
        O[s].append(acc(np.concatenate([sm(to[q], s) for q in parts]), to))
for s in SIG:
    print(f"GT smoothed sigma {s:4d}: ACC-H {np.mean(H[s]):.5f}  ACC-O {np.mean(O[s]):.5f}")
