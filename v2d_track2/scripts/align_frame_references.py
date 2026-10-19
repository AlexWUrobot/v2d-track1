"""Translate Tier 3 frame references so each object's first visible frame matches Tier 1.

The organisers allow a rigid alignment to the first frame of the Tier 1 trajectory for Tier 3. The
packer converts each rollout through the first-frame difference between the evaluator's reference
and these frame references, so translating the references shifts the submitted rollouts the same way;
the trained policies are unchanged. Only the translation is aligned (see tier3_to_soma.py).

    python scripts/align_frame_references.py --refs work/tier3/frame_references \
        --tier1 <data>/track_2/tier_1_multiview_caption --out work/tier3/frame_references_aligned
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--tier1", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.refs.glob("episode_*.npz")):
        ep = int(path.stem.split("_")[1])
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        clean = np.asarray(pq.read_table(args.tier1 / f"data/chunk-000/episode_{ep:06d}.parquet",
                                         columns=["observation.object.pose"]).column(0).to_pylist())
        first = int(np.argmax(np.linalg.norm(clean[:, 3:], axis=1) > 1e-6))
        row = int(np.flatnonzero(data["frame_index"] == first)[0])
        shift = clean[first, :3] - data["pose_xyzw"][row, 0, :3]
        data["pose_xyzw"] = data["pose_xyzw"].copy()
        data["pose_xyzw"][:, :, :3] += shift
        np.savez(args.out / path.name, **data)
        print(f"episode {ep:2d}: shift {np.round(shift * 100, 1)} cm")


if __name__ == "__main__":
    main()
