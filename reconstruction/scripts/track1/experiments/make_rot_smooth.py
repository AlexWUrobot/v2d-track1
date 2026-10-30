"""Variants of all_base with extra Gaussian smoothing on chosen pose columns: make_rot_smooth.py <name> <col0> <col1> <sigma>"""
import shutil, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
name, c0, c1, sig = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
src, out = Path("data/t1val/variants/all_base"), Path(f"data/t1val/variants/{name}")
out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("episode_*.npz")):
    d = dict(np.load(f, allow_pickle=True))
    p = np.unwrap(d["pose"].astype(np.float64), axis=0)
    p[:, c0:c1] = gaussian_filter1d(p[:, c0:c1], sig, axis=0, mode="nearest")
    d["pose"] = p.astype(d["pose"].dtype)
    np.savez(out / f.name, **d)
    shutil.copy2(str(f).replace(".npz", "_object.glb"), out / f"{f.stem}_object.glb")
