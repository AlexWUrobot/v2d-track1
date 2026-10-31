"""Give single-track episodes a second track: average human pose and object translation of the base run and a
plain rerun on another GPU type (data/track1_ctl; validation eps 3/13/18 CD-O 16.75 -> 15.35, CD-H 5.13 -> 5.04),
after smoothing both the same way, and write them over a copy of an existing submission folder.
    python3 scripts/track1/experiments/merge_second_track.py <into dir> <base smoothed dir> <rerun smoothed dir> <out> <eps...>"""
import shutil, sys
from pathlib import Path
import numpy as np
into, A, B, out = map(Path, sys.argv[1:5])
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(into, out)
for ep in sys.argv[5:]:
    n = f"episode_{int(ep):06d}.npz"
    a, b = dict(np.load(A / n)), np.load(B / n)
    for k in ("pose", "object_translation"):
        a[k] = (a[k] + b[k]) / 2
    np.savez(out / n, **a)
