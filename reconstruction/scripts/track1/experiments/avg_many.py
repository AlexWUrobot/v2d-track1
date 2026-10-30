"""Mean object translation over N tracks, rest from the first: python3 data/t1val/avg_many.py <out> <eps,> <dir>..."""
import shutil, sys
from pathlib import Path
import numpy as np
out, eps, dirs = Path(sys.argv[1]), sys.argv[2].split(","), [Path(d) for d in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
for ep in eps:
    n = f"episode_{int(ep):06d}"
    t = [dict(np.load(d / f"{n}.npz")) for d in dirs]
    t[0]["object_translation"] = np.mean([x["object_translation"] for x in t], 0)
    np.savez(out / f"{n}.npz", **t[0]); shutil.copyfile(dirs[0] / f"{n}_object.glb", out / f"{n}_object.glb")
