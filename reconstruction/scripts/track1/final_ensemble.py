"""Combine K independent CARI4D runs of the same episodes into one Track 1 submission folder.

The final pipeline for any new video, with no per-episode choices:
    1. run CARI4D K times (different GPU types, or FP_SEED in retrack_remote.sh) -> K submission_episodes folders
    2. this script: smooth every run with one recipe, drop runs that duplicate another (mean object distance under
       --dedupe-cm; same-GPU-type runs often come out identical), then take the per-frame median of the human pose
       and object translation over the distinct runs (mean when only two are left)
    3. optionally object_hand_clearance.py on the result (PEN; moves the object a few cm, so it costs some CD-O)

Object rotation, shape, scale and the mesh come from the first run that has the episode.

    python scripts/track1/final_ensemble.py --runs runA/submission_episodes runB/submission_episodes runC/... \
        --out data/final/submission_episodes
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from smooth_submission import smooth_episode

# one recipe for every board (default): human sigma 4 with root translation 6 / rotation 4, object 8 sideways and
# 20 along the camera ray
RECIPE = dict(sigma_human=4.0, sigma_rt=6.0, sigma_rr=4.0, sigma_object=8.0, sigma_od=20.0)


def mean_distance_cm(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    return float(np.linalg.norm(a[:n] - b[:n], axis=1).mean() * 100)


def episode_combine(runs: list[dict], dedupe_cm: float, reduce_name: str = "auto") -> tuple[dict, int]:
    """Per-frame median (mean for two) of pose and object translation over the runs that are not duplicates."""
    distinct: list[dict] = []
    for r in runs:
        if all(mean_distance_cm(r["object_translation"], k["object_translation"]) >= dedupe_cm for k in distinct):
            distinct.append(r)
    out = dict(distinct[0])
    reduce = np.median if reduce_name == "median" or (reduce_name == "auto" and len(distinct) >= 3) else np.mean
    for key in ("pose", "object_translation"):
        out[key] = reduce([r[key] for r in distinct], axis=0).astype(distinct[0][key].dtype)
    return out, len(distinct)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="raw submission_episodes folders, one per run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dedupe-cm", type=float, default=0.05)
    ap.add_argument("--reduce", choices=["auto", "mean", "median"], default="auto",
                    help="auto: median for 3+ distinct runs, else mean (3-run validation: mean CD-O 13.91 / ACC-O 0.0550, "
                         "median 13.97 / 0.0570)")
    for k, v in RECIPE.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    args = ap.parse_args()
    recipe = {k: getattr(args, k) for k in RECIPE}
    args.out.mkdir(parents=True, exist_ok=True)
    for f in sorted(args.runs[0].glob("episode_*.npz")):
        have = [d for d in args.runs if (d / f.name).exists()]
        runs = [smooth_episode(dict(np.load(d / f.name, allow_pickle=True)), **recipe) for d in have]
        out, n = episode_combine(runs, args.dedupe_cm, args.reduce)
        np.savez(args.out / f.name, **out)
        for extra in f.parent.glob(f.stem + "_*"):
            shutil.copy2(extra, args.out / extra.name)
        print(f"{f.stem}: {len(have)} runs, {n} distinct")


if __name__ == "__main__":
    main()
