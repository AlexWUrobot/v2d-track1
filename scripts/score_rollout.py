"""Score a FlashCHORD evaluation rollout (object_trajectories parquet) against public ground truth.

Takes world 0's achieved poses per object (rows numbered by reference_frame, one per video
frame when trained with sim.fps = source fps and motion_speed = 1) and scores them with the
same metric code as score_episode.py. Also scores the rollout's own reference (the
reconstruction as the policy saw it), which bounds what the policy can reach.

    python scripts/score_rollout.py --episode 0 --rollout results/<run>/episode_000000.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from score_episode import per_object_errors, reference_poses, score


def rollout_poses(path: Path, names: list[str], prefix: str) -> np.ndarray:
    t = pq.read_table(path).to_pandas()
    t = t[t.environment_id == t.environment_id.min()]
    cols = [f"{prefix}_position_{a}" for a in "xyz"] + [f"{prefix}_quaternion_{a}" for a in "xyzw"]
    out = []
    for n in names:
        o = t[t.object_body_name == n].sort_values("reference_frame")
        out.append(o[cols].to_numpy(dtype=np.float64))
    return np.stack(out, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--rollout", type=Path, required=True)
    args = ap.parse_args()
    ref, names, _ = reference_poses(args.episode)
    result = {"episode": args.episode}
    for label, prefix in (("policy", "achieved"), ("reconstruction", "reference")):
        a = rollout_poses(args.rollout, names, prefix)
        if len(a) != len(ref):
            raise ValueError(f"rollout has {len(a)} frames, ground truth {len(ref)}: check sim.fps/motion_speed")
        result[label] = {**{k: round(v, 4) for k, v in score(a, ref, names).items()},
                         "per_object": per_object_errors(a, ref, names)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
