"""Scale each Track 1 object about the camera by k = ratio ** power, from object_scale_check (v2d_cari4d image, CPU).

On the Tier 1 validation episodes the object's position error is mostly depth along the camera ray: objects sit
about 5% too far (14 cm at 3 m), which is most of CD-O. Scaling the object's size and translation together by k
about the camera centre leaves its image unchanged, so the video alone does not fix k. object_scale_check's ratio
(CARI4D's person-scaled depth inside the object mask over the depth of the tracked mesh's front surface) does,
and on the validation episodes the CD-O-optimal k is its square root (episode 5: ratio 0.906, best k 0.95;
episode 7: 0.896, 0.955). The ratio is measured on the episode's final CARI4D run, as the batch's own check may
predate a rescale. Episodes without a usable ratio (fewer than MIN_FRAMES frames) are copied unchanged.
On 14 validation episodes the ratio is only reliable when it calls for a large correction: below 0.95, CD-O
14.12 -> 12.51; applied everywhere, 12.87 (episode 13: ratio 0.959, yet its object needs to move away, k 1.06).
--max-ratio leaves episodes whose ratio is at or above it unchanged.
Predictions are in camera coordinates.

    python scripts/track1/object_camera_scale.py --work data/track1 --pred data/track1/submission_episodes --out <folder>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_scale_check import episode_scale_ratio  # noqa: E402

MIN_FRAMES = 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="run_track1_batch work folder (holds epNNN/cari4d)")
    ap.add_argument("--pred", type=Path, required=True, help="folder of Track 1 episode NPZs + _object meshes")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--power", type=float, default=0.5, help="k = ratio ** power")
    ap.add_argument("--max-ratio", type=float, help="only rescale episodes whose ratio is below this")
    ap.add_argument("--episodes", type=int, nargs="*")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for npz in sorted(args.pred.glob("episode_*.npz")):
        ep = int(npz.stem[8:])
        if args.episodes and ep not in args.episodes:
            continue
        check = episode_scale_ratio(args.work / f"ep{ep:03d}")
        usable = check["ratio"] is not None and check["frames"] >= MIN_FRAMES
        if usable and args.max_ratio is not None and check["ratio"] >= args.max_ratio:
            usable = False
        k = check["ratio"] ** args.power if usable else 1.0
        d = dict(np.load(npz))
        d["object_scale"] = np.float64(float(d["object_scale"]) * k)
        d["object_translation"] = d["object_translation"] * k
        np.savez(args.out / npz.name, **d)
        shutil.copyfile(str(npz).replace(".npz", "_object.glb"), args.out / f"{npz.stem}_object.glb")
        report[ep] = {**check, "k": k}
        print(f"episode {ep}: ratio {check['ratio']} over {check['frames']} frames -> k {k:.3f}", flush=True)
    (args.out / "camera_scale.json").write_text(json.dumps({"power": args.power, "max_ratio": args.max_ratio, "episodes": report}, indent=1))


if __name__ == "__main__":
    main()
