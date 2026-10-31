"""Mean human pose AND object translation of two raw tracks (base run and re-track) for the re-tracked episodes,
rest from the base; then smooth (v15: sigma-human 4, sigma-object 6). Validation 8 eps CD-H 8.55 -> 8.50,
CD-O 12.23 -> 12.07 (raw).
    python3 scripts/track1/experiments/avg_human.py data/track1/submission_episodes data/track1_rt/submission_episodes \
        data/track1/raw_avgH data/track1/retrack_eps_all.tsv"""
import shutil, sys
from pathlib import Path
import numpy as np
A, B, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
O.mkdir(parents=True, exist_ok=True)
for f in A.glob("episode_*"):
    shutil.copyfile(f, O / f.name)
for ep in [int(line.split("\t")[0]) for line in open(sys.argv[4])]:
    n = f"episode_{ep:06d}"
    a, b = dict(np.load(A / f"{n}.npz")), dict(np.load(B / f"{n}.npz"))
    for k in ("pose", "object_translation"):
        b[k] = (a[k] + b[k]) / 2
    np.savez(O / f"{n}.npz", **b)
    shutil.copyfile(B / f"{n}_object.glb", O / f"{n}_object.glb")
