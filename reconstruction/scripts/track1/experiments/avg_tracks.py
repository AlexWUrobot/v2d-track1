"""Average the object translation of two independent tracks (camscale'd base and re-track), keeping B's
rotation, mesh, scale and human: python3 data/t1val/avg_tracks.py <A dir> <B dir> <out> <wB> <eps...>"""
import shutil, sys
from pathlib import Path
import numpy as np
A, B, out, w = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
for ep in sys.argv[5:]:
    n = f"episode_{int(ep):06d}"
    a, b = dict(np.load(A / f"{n}.npz")), dict(np.load(B / f"{n}.npz"))
    b["object_translation"] = w * b["object_translation"] + (1 - w) * a["object_translation"]
    np.savez(out / f"{n}.npz", **b)
    shutil.copyfile(B / f"{n}_object.glb", out / f"{n}_object.glb")
