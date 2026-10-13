"""Score whatever Track 2 evaluator trajectories exist, the way the leaderboard will.

pack_submission.py refuses to run until all 30 episodes exist; this uses the same kit code
(frame conversion against the tier input, metrics against the clean Tier 1 reference) on any
subset, so budgets and checkpoints can be compared early.

    python scripts/score_local.py --kit <v2d_submission_kit> --dataset-root <challenge data> \
        --tier tier1 --results work/tier1/results [--frame-references DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--tier", choices=["tier1", "tier2", "tier3"], required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--frame-references", type=Path)
    args = ap.parse_args()

    sys.path.insert(0, str(args.kit / "tools"))
    sys.path.insert(0, str(args.kit))
    import pack_submission as pk
    from v2dlb import object_pose as op
    from v2dlb.dataset import participant_input_reference_root, participant_reference_root
    from v2dlb.submission_parquet import read_trajectory
    from v2dlb.trajectory import read_track
    from v2dlb.vertices import mesh_path_for, sample_vertices

    spec = json.loads((args.kit / "config/tracks.json").read_text())["tracks"][f"track_2_{args.tier}"]
    clean_root = participant_reference_root(args.dataset_root, spec)
    input_root = args.frame_references or participant_input_reference_root(args.dataset_root, spec)
    trajectories = {}
    for path in sorted(args.results.glob("episode_*.parquet")):
        t = read_trajectory(path)
        if len(np.unique(t.world_index)) != 1:
            raise SystemExit(f"{path.name}: evaluate with world_count=1, as the leaderboard expects")
        trajectories[t.episode_index] = t
    if not trajectories:
        raise SystemExit(f"no episode_*.parquet under {args.results}")
    reference = {r.episode_index: r for r in read_track(clean_root, sorted(trajectories))}

    rows = []
    for episode, traj in sorted(trajectories.items()):
        ref = reference[episode]
        frame_of = {int(f): i for i, f in enumerate(traj.frame_index)}
        missing = [int(f) for f in ref.frame_index if int(f) not in frame_of]
        if missing:
            print(f"episode {episode}: rollout is missing {len(missing)} scored frames, skipped")
            continue
        order = [frame_of[int(f)] for f in ref.frame_index]
        released = pk.input_frame_reference(input_root, episode, ref.frame_index, 1, ref.object_names)
        pose, gap_m, gap_rad, _ = pk.convert_track2_frame(
            traj.pose_xyzw[order], traj.reference_xyzw[order], released)
        # (T, worlds, bodies, 7), as op._episode_tensors builds it for the host scorer.
        achieved = op._normalise_quaternions(pose.reshape(len(order), 1, 1, 7), "achieved", ValueError)
        clean = op._normalise_quaternions(ref.pose_xyzw.reshape(len(order), 1, 1, 7), "reference", ValueError)
        verts = np.stack([sample_vertices(mesh_path_for(clean_root / "mesh", ref.object_names[0]))])
        scores = {m: op.episode_metric(m, achieved, clean, [0], verts) for m in spec["metrics"]}
        rows.append((episode, scores, gap_m))
        print(f"episode {episode:2d}: " + "  ".join(f"{m}={v:.4f}" for m, v in scores.items())
              + f"  (frame-conversion residual {gap_m * 1000:.2f} mm)")
    if rows:
        print(f"mean over {len(rows)} episodes: " + "  ".join(
            f"{m}={np.mean([r[1][m] for r in rows]):.4f}" for m in spec["metrics"]))


if __name__ == "__main__":
    main()
