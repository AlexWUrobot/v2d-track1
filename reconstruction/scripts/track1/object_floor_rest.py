"""Object depth from the floor: an object resting on the floor should touch the floor plane the walking person defines. Frames where our
object's lowest point is within --near of our floor (fit_plane through the lowest foot points) count as resting; the
median ray factor that puts the lowest point on the plane, over those frames, scales the object translation of the
whole episode (needs --min-frac of frames resting). --offset is the target height of the lowest point: our foot
plane sits a few cm above the soles, so resting objects read below it.

Validation CD-O (on contact depth h50_1h; 14 original / 15 new tier-1 episodes, current 12.12 / 18.09):
    --offset -0.045: 10.52 / 18.44    --offset 0: 12.38 / 17.61   (per-episode swings up to 11 cm both ways)

    python scripts/track1/object_floor_rest.py --pred <dir> --out <dir> --kit /k --mhr-model ...   (v2d_cari4d image)"""
import argparse
import json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tier1_validation as tv
from floor_constrain import fit_plane

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pred", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--kit", type=Path, required=True)
ap.add_argument("--mhr-model", type=Path, required=True)
ap.add_argument("--near", type=float, default=0.12, help="m; a lowest point this close to the target height is resting")
ap.add_argument("--min-frac", type=float, default=0.2, help="fraction of frames that must be resting")
ap.add_argument("--strength", type=float, default=1.0)
ap.add_argument("--offset", type=float, default=0.0, help="m; target height of the lowest point above the foot plane")
a = ap.parse_args()
pred, out, near, min_frac, strength, offset = a.pred, a.out, a.near, a.min_frac, a.strength, a.offset
ms, bm = tv.kit_modules(a.kit)
body = tv.TorchMHR(a.mhr_model, device="cuda")
out.mkdir(parents=True, exist_ok=True)
rep = {}
for f in sorted(pred.glob("episode_*.npz")):
    for extra in f.parent.glob(f.stem + "_*"):
        shutil.copy2(extra, out / extra.name)
    d = dict(np.load(f, allow_pickle=True)); T = len(d["pose"])
    V, _ = body(np.concatenate([d["pose"], np.broadcast_to(d["scales"], (T, 68))], 1), d["shape"]); V = np.asarray(V, float)
    down = np.median(V[:, V[0, :, 1].argmax()] - V[:, V[0, :, 1].argmin()], axis=0); down /= np.linalg.norm(down)
    k = max(1, int(0.02 * V.shape[1]))
    idx = np.argsort(-(V @ down), axis=1)[:, :k]
    foot = np.take_along_axis(V, idx[..., None], axis=1).mean(1)
    n, dd, _ = fit_plane(foot)
    if n @ down > 0: n, dd = -n, -dd
    mv, _ = bm(Path(str(f).replace(".npz", "_object.glb")), 4096, 4096)
    loc = np.asarray(mv, float)[::4]
    R = np.asarray(d["object_rotation"], float); t = np.asarray(d["object_translation"], float)
    s = float(np.asarray(d["object_scale"]).reshape(()))
    P = s * np.einsum("kj,tij->tki", loc, R) + t[:, None]
    h = P @ n + dd
    low = P[np.arange(T), h.argmin(1)]
    rest = np.abs(h.min(1) - offset) < near
    lam = 1.0
    if rest.mean() >= min_frac:
        lam = float(np.clip(np.median((offset - dd) / (low[rest] @ n)), 0.85, 1.15))
    lam = 1 + strength * (lam - 1)
    d["object_translation"] = (t * lam).astype(np.asarray(d["object_translation"]).dtype)
    np.savez(out / f.name, **d)
    rep[int(f.stem[8:])] = {"rest_frac": round(float(rest.mean()), 2), "factor": round(lam, 3)}
    print(f"episode {int(f.stem[8:])}: rest {rest.mean():.2f} factor {lam:.3f}", flush=True)
json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "episodes": rep}, open(out / "floor_rest.json", "w"), indent=1)
