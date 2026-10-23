"""Copy an episode's motion with the reference hand-object contact labels filled in while an object is lifted.

The reconstruction labels contact per hand link from hand-object proximity, so a thin object (the
wooden spoon) held 1-3 cm off its true surface loses its labels for long stretches of a lift
(episode 36: 32% of lifted frames). On those frames the tracking objective's unintended-contact term
(-10) penalises touching the very object the reference is carrying. For each lifted frame where no hand
touches an object, this copies the contacts of the nearest frame (same hand, same object, within
--max-gap frames) rigidly with the object: points and normals are expressed in the object frame
there and re-posed here. Poses, meshes and robot fields are unchanged, so rollouts stay frame-aligned.

    python scripts/make_contact_fill_variant.py --episode 36 --suffix contactfill
    MOTION_SEQ=t3_evaluation_000036_contactfill scripts/train_episode.sh evaluation 36 contactfill ...
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

MOTION = (Path(__file__).resolve().parent.parent / "motion").resolve()

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--episode", type=int, required=True)
ap.add_argument("--split", default="evaluation")
ap.add_argument("--suffix", required=True)
ap.add_argument("--lift", type=float, default=0.01, help="m above the first-frame height that counts as lifted")
ap.add_argument("--max-gap", type=int, default=90, help="farthest source frame to copy contacts from")
ap.add_argument("--max-reach", type=float, default=0.05,
                help="m: copied contacts must lie this close (median) to that hand's reference frames")
args = ap.parse_args()

seq = f"t3_{args.split}_{args.episode:06d}"
var = f"{seq}_{args.suffix}"
src_assets, dst_assets = MOTION / "merged" / seq / "assets", MOTION / "merged" / var / "assets"
if dst_assets.parent.exists():
    shutil.rmtree(dst_assets.parent)
shutil.copytree(src_assets.parent, dst_assets.parent)

src_dir = next((MOTION / "processed" / f"sequence_id={seq}").glob("robot_name=*"))
dst_dir = MOTION / "processed" / f"sequence_id={var}" / src_dir.name
if dst_dir.parent.exists():
    shutil.rmtree(dst_dir.parent)
dst_dir.mkdir(parents=True)


def fill(row: dict) -> dict:
    pos = np.asarray(row["object_body_position"], dtype=np.float64)  # (T, B, 3)
    rot = Rotation.from_quat(np.asarray(row["object_body_wxyz"], dtype=np.float64)[..., [1, 2, 3, 0]].reshape(-1, 4))
    rot = rot.as_matrix().reshape(*pos.shape[:2], 3, 3)
    T, B = pos.shape[:2]
    sides = {s: {k: np.array(row[f"mano_{s}_object_contact_{k}"]) for k in ("positions", "normals", "part_ids")}
             for s in ("right", "left")}
    hand = {s: np.asarray(row[f"robot_{s}_frames"], dtype=np.float64)[:, :, :3] for s in sides}
    filled = 0
    for b in range(B):
        lifted = np.flatnonzero(pos[:, b, 2] - pos[0, b, 2] > args.lift)
        has = {s: np.flatnonzero((c["part_ids"] == b + 1).any(1)) for s, c in sides.items()}
        for t in lifted:
            if any((c["part_ids"][t] == b + 1).any() for c in sides.values()):
                continue
            # the hand whose labelled contact with this object is nearest in time, if it is free now and its
            # reference frames actually reach the re-posed contact points
            best = None
            for s, frames in has.items():
                if len(frames) == 0 or (sides[s]["part_ids"][t] > 0).any():
                    continue
                src = frames[np.argmin(np.abs(frames - t))]
                if abs(src - t) > args.max_gap or (best is not None and abs(src - t) >= abs(best[1] - t)):
                    continue
                c = sides[s]
                k = c["part_ids"][src] == b + 1
                p = (c["positions"][src, k] - pos[src, b]) @ rot[src, b] @ rot[t, b].T + pos[t, b]  # rigid with object
                reach = np.median(np.linalg.norm(hand[s][t][None] - p[:, None], axis=2).min(1))
                if reach <= args.max_reach:
                    best = (s, src, k, p)
            if best is None:
                continue
            s, src, k, p = best
            c = sides[s]
            c["positions"][t, k] = p
            c["normals"][t, k] = c["normals"][src, k] @ rot[src, b] @ rot[t, b].T
            c["part_ids"][t, k] = b + 1
            filled += 1
        print(f"{row['object_body_names'][b]}: {len(lifted)} lifted frames; with contact "
              f"{np.mean([any((c['part_ids'][t] == b + 1).any() for c in sides.values()) for t in lifted]) * 100 if len(lifted) else 0:.0f}% after fill")
    print(f"filled {filled} frames")
    for s, c in sides.items():
        for k, v in c.items():
            row[f"mano_{s}_object_contact_{k}"] = v.astype(np.int32 if k == "part_ids" else np.float32).tolist()
    return row


for f in src_dir.glob("*.parquet"):
    table = pq.read_table(f)
    rows = table.to_pylist()
    for row in rows:
        for col in ("object_urdf_paths", "object_mesh_paths"):
            row[col] = [p.replace(str(src_assets), str(dst_assets)) for p in row[col]]
        fill(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), dst_dir / f.name)
stage = MOTION / "reconstructed_stage"
shutil.copy(stage / f"{seq}_support.usda", stage / f"{var}_support.usda")
print(f"wrote {var}")
