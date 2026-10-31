"""Mean human pose and object translation over N tracks (same smoothing) for the given episodes, mesh and the rest
from the first track, written over a copy of an existing submission folder:
    python3 scripts/track1/experiments/avg3_tracks.py <into> <out> <eps,> <track dir>..."""
import shutil, sys
from pathlib import Path
import numpy as np
into, out, eps, dirs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(","), [Path(d) for d in sys.argv[4:]]
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(into, out)
for ep in eps:
    n = f"episode_{int(ep):06d}"
    t = [dict(np.load(d / f"{n}.npz")) for d in dirs]
    for k in ("pose", "object_translation"):
        t[0][k] = np.mean([x[k] for x in t], 0)
    np.savez(out / f"{n}.npz", **t[0])
    shutil.copyfile(dirs[0] / f"{n}_object.glb", out / f"{n}_object.glb")
