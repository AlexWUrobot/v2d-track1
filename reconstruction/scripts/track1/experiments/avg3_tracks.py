"""Mean human pose and object translation over N tracks (same smoothing) for the given episodes, mesh and the rest
from the first track, written over a copy of an existing submission folder:
    python3 scripts/track1/experiments/avg3_tracks.py [--median] <into> <out> <eps,> <track dir>...
--median takes the per-frame, per-element median instead (with 3 tracks it drops a single outlying run)"""
import shutil, sys
from pathlib import Path
import numpy as np
args = sys.argv[1:]
reduce = np.median if args[0] == "--median" else np.mean
args = args[1:] if args[0] == "--median" else args
into, out, eps, dirs = Path(args[0]), Path(args[1]), args[2].split(","), [Path(d) for d in args[3:]]
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(into, out)
for ep in eps:
    n = f"episode_{int(ep):06d}"
    t = [dict(np.load(d / f"{n}.npz")) for d in dirs]
    for k in ("pose", "object_translation"):
        t[0][k] = reduce([x[k] for x in t], 0)
    np.savez(out / f"{n}.npz", **t[0])
    shutil.copyfile(dirs[0] / f"{n}_object.glb", out / f"{n}_object.glb")
