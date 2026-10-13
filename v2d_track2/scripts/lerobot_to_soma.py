"""Convert one Track 2 LeRobot episode into the raw SOMA folder that soma_to_g1.py reads.

    python scripts/lerobot_to_soma.py --tier-root <dataset>/track_2/tier_1_multiview_caption \
        --episode 0 --out work/tier1/soma_raw

Writes <out>/<sequence_id>/ with
    soma_params.npz                        77-joint SOMA-X MHR parameters (keep_root=False)
    poses.npy                              (T, 4, 4) world_T_object, source OpenCV world
    ground_plane.json                      fitted plane, same frame
    reconstructed_mesh/output_aligned.glb  copy of the released object mesh

Frames where the object is not visible have zero poses in the release; they are filled by
interpolating between the nearest visible frames (held at the ends).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp


def episode_meta(tier_root: Path, episode: int) -> dict:
    with open(tier_root / "meta/episodes_metadata.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if row["episode_index"] == episode:
                return row
    raise KeyError(f"episode {episode} not in {tier_root}/meta/episodes_metadata.jsonl")


def joint_names(tier_root: Path) -> list[str]:
    info = json.loads((tier_root / "meta/info.json").read_text())
    names = info["features"]["observation.human.pose"]["names"]
    return [n.rsplit(".", 1)[0] for n in names[::3]]


def fill_invisible(pose7: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """[x,y,z,qw,qx,qy,qz] per frame -> (T,4,4), interpolating frames without a pose."""
    idx = np.flatnonzero(visible)
    if idx.size == 0:
        raise ValueError("object is never visible")
    t = np.arange(len(pose7))
    pos = np.stack([np.interp(t, idx, pose7[idx, k]) for k in range(3)], axis=1)
    rot = Slerp(idx, Rotation.from_quat(pose7[idx, 3:], scalar_first=True))(np.clip(t, idx[0], idx[-1]))
    out = np.tile(np.eye(4), (len(pose7), 1, 1))
    out[:, :3, :3] = rot.as_matrix()
    out[:, :3, 3] = pos
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier-root", type=Path, required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta = episode_meta(args.tier_root, args.episode)
    table = pq.read_table(args.tier_root / f"data/chunk-000/episode_{args.episode:06d}.parquet").to_pandas()
    col = lambda name: np.stack(table[name].to_numpy()).astype(np.float32)  # noqa: E731

    names = joint_names(args.tier_root)
    poses = col("observation.human.pose").reshape(len(table), len(names), 3)
    dst = args.out / meta["sequence_id"]
    (dst / "reconstructed_mesh").mkdir(parents=True, exist_ok=True)

    np.savez(
        dst / "soma_params.npz",
        poses=poses,
        transl=col("observation.human.translation"),
        joint_names=np.array(names),
        identity_model_type=np.array("mhr"),
        identity_coeffs=col("observation.human.identity_coeffs"),
        scale_params=col("observation.human.scale_params"),
        bone_length_flexibles=col("observation.human.bone_length_flexibles"),
        unit=np.array("meters"),
        keep_root=np.array(False),
    )
    visible = table["observation.object.visible"].to_numpy().astype(bool)
    np.save(dst / "poses.npy", fill_invisible(col("observation.object.pose").astype(np.float64), visible))
    shutil.copyfile(args.tier_root / meta["ground_plane"], dst / "ground_plane.json")
    shutil.copyfile(args.tier_root / meta["mesh"], dst / "reconstructed_mesh/output_aligned.glb")
    (dst / "episode.json").write_text(json.dumps({**meta, "invisible_frames": int((~visible).sum())}, indent=2))
    print(f"episode {args.episode} -> {dst} ({len(table)} frames, {int((~visible).sum())} filled)")


if __name__ == "__main__":
    main()
