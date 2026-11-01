"""Optional last step of the final pipeline: keep object_hand_clearance.py's push out of the hands, but smoothed in time.

The clearance moves the object frame by frame, which wrecks ACC-O (14-episode validation 0.056 -> 1.43). Smoothing
its per-frame shift instead (sigma 12 frames) keeps most of the PEN gain and the ACC-O score, for some CD-O:
    ACC recipe              CD-O 14.38  ACC-O 0.0555  PEN 0.0175
    + clearance             CD-O 15.68  ACC-O 1.426   PEN 0.0000
    + clearance, sigma 12   CD-O 15.29  ACC-O 0.0563  PEN 0.0045

    python scripts/track1/clearance_blend.py <ensembled> <ensembled + object_hand_clearance.py> <out> [--sigma 12]
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from smooth_submission import smooth

ap = argparse.ArgumentParser()
ap.add_argument("base", type=Path)
ap.add_argument("cleared", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--sigma", type=float, default=12.0)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
for f in sorted(args.base.glob("episode_*.npz")):
    d = dict(np.load(f, allow_pickle=True))
    shift = np.load(args.cleared / f.name)["object_translation"] - d["object_translation"]
    d["object_translation"] = (d["object_translation"] + smooth(shift, args.sigma)).astype(d["object_translation"].dtype)
    np.savez(args.out / f.name, **d)
    for extra in f.parent.glob(f.stem + "_*"):
        shutil.copy2(extra, args.out / extra.name)
