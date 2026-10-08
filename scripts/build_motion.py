"""Build the multi-object ManoSharpaData "loaded" Parquet for one reconstructed episode.

The stock ego_recon loader takes one object per result bundle. Track 3 episodes have up to two,
reconstructed in separate runs, so this script:

  1. merges them into one bundle: camera trajectory and both hands from the reference
     object's gravity-aligned bundle, every object's pose from traj.npz (jump-filtered,
     scan-frame canonical) moved into that gravity-aligned world;
  2. writes each object's visual/collision STL and a single-link rigid URDF;
  3. runs EgoReconMultiLoader (a subclass of the stock loader that only replaces the
     object-specific methods) to write the loaded Parquet, which ego_recon_to_sharpa.py
     then retargets.

Object body names are the Track 3 roster names in roster order, as pack_submission.py requires.

    python scripts/build_motion.py --split public --episode 0
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from robotic_grounding.retarget.naming import make_usd_safe
from v2d.task_library_loader.lib.dataset_loader_base import (
    DatasetLoaderBase,
    SequenceInfo,
    load_meshes_to_device,
    poses_to_root_position_and_axis_angle,
)
from v2d.task_library_loader.lib.ego_recon_loader import EgoReconDatasetLoader

ROOT = Path(__file__).resolve().parent.parent
MANO_DIR = ROOT.parent / "video_to_data/reconstruction/data/weights/mano"
FPS = 20.25411910142744  # Track 3 info.json; the stock ego loader assumes 30
HAND_KEYS = ("betas", "wrist_orient_in_camera", "wrist_trans_in_camera", "finger_pose", "is_valid")
STL_MAX_FACES = 20000
# The table top sits this high above the simulator floor. Hands rest beside or below the table
# (down to ~0.7 m below its top), so with the top at z=0 they would be inside the floor; lifted,
# support_recon builds a table-height support disk under the resting objects instead.
TABLE_HEIGHT = 1.0


def pose7_to_mat(p: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    M = np.tile(np.eye(4), (len(p), 1, 1))
    M[:, :3, :3] = Rotation.from_quat(p[:, 3:]).as_matrix()
    M[:, :3, 3] = p[:, :3]
    return M


def write_rigid_asset(name: str, mesh_path: Path, out_dir: Path, mass: float = 0.3) -> tuple[Path, Path]:
    """<name>_visual.stl (decimated) + <name>_rigid.urdf with a surface-uniform inertia estimate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(mesh_path, force="mesh")
    if len(mesh.faces) > STL_MAX_FACES:
        mesh = mesh.simplify_quadric_decimation(face_count=STL_MAX_FACES)
    stl = out_dir / f"{name}_visual.stl"
    mesh.export(stl)
    pts, _ = trimesh.sample.sample_surface(mesh, 20000, seed=0)
    c = pts - pts.mean(axis=0)
    inertia = mass * (np.eye(3) * (c**2).sum(axis=1).mean() - (c.T @ c) / len(c))
    urdf = out_dir / f"{name}_rigid.urdf"
    urdf.write_text(f"""<?xml version="1.0" ?>
<robot name="{name}">
  <mujoco><compiler meshdir="./" balanceinertia="true" discardvisual="false"/></mujoco>
  <link name="object">
    <inertial>
      <origin xyz="{c.mean(0)[0]:.6f} {c.mean(0)[1]:.6f} {c.mean(0)[2]:.6f}" rpy="0 0 0"/>
      <mass value="{mass}"/>
      <inertia ixx="{inertia[0,0]:.8f}" ixy="{inertia[0,1]:.8f}" ixz="{inertia[0,2]:.8f}" iyy="{inertia[1,1]:.8f}" iyz="{inertia[1,2]:.8f}" izz="{inertia[2,2]:.8f}"/>
    </inertial>
    <visual><origin rpy="0 0 0" xyz="0 0 0"/><geometry><mesh filename="{stl.name}" scale="1 1 1"/></geometry></visual>
    <collision><origin rpy="0 0 0" xyz="0 0 0"/><geometry><mesh filename="{stl.name}" scale="1 1 1"/></geometry></collision>
  </link>
</robot>
""")
    return stl, urdf


def build_merged_bundle(ep_dir: Path, run_suffix: str, out: Path, hand_suffix: str | None = None) -> dict:
    """result.npz with K objects in the gravity-aligned world of the reference object's run.

    hand_suffix selects a different run of the first object to take the hands from (see
    config/ref_frames.json "hands"); its camera trajectory is used for the hands only.
    """
    objects = json.loads((ep_dir / "episode.json").read_text())["objects"]
    names = [o["name"] for o in objects]
    traj = np.load(ep_dir / "traj.npz")
    assert [str(n) for n in traj["objects"]] == names, "traj.npz object order differs from episode.json"
    ref_run = ep_dir / f"{names[0]}{run_suffix}"
    bundle = np.load(ref_run / "result_slam_gravity_aligned" / "result.npz")
    c2w_grav = bundle["camera_to_world_transform"].astype(np.float64)
    c2w_slam = traj["camera_to_world"]  # the world traj.npz poses are expressed in
    # gravity world <- slam world, constant over time; checked across all frames.
    G = c2w_grav @ np.linalg.inv(c2w_slam)
    spread = np.abs(G - G[0]).max()
    if spread > 1e-4:
        raise ValueError(f"gravity bundle and traj.npz cameras are not related by one transform ({spread:.2e})")
    o2w = G[0] @ pose7_to_mat(traj["poses"].reshape(-1, 7)).reshape(len(c2w_slam), len(names), 4, 4)

    out.mkdir(parents=True, exist_ok=True)
    arrays = {"camera_to_world_transform": c2w_grav, "object_to_world_transform": o2w.transpose(1, 0, 2, 3),
              "object_names": np.array(names)}
    hands = bundle
    if hand_suffix is not None:
        hands = np.load(ep_dir / f"{names[0]}{hand_suffix}" / "result_slam_gravity_aligned" / "result.npz")
        # Hands are stored in the camera frame, so they only need the same per-frame camera; the
        # hand run's camera trajectory differs from ours by a constant world transform at most.
        assert len(hands["camera_to_world_transform"]) == len(c2w_grav)
    for side in ("left", "right"):
        for k in HAND_KEYS:
            arrays[f"hand_{side}_{k}"] = hands[f"hand_{side}_{k}"]
    np.savez(out / "result.npz", **arrays)

    meshes = {}
    for o in objects:
        src = Path(o["mesh"]) if o["mesh"] else ep_dir / "meshes" / f"{o['name']}.obj"
        stl, urdf = write_rigid_asset(o["name"], src, out / "assets")
        meshes[o["name"]] = {"mesh": str(stl), "urdf": str(urdf)}
    manifest = {"objects": names, "reference_run": str(ref_run), "assets": meshes, "fps": FPS}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@dataclass
class MultiSource:
    npz_path: Path
    names: list[str]
    mesh_paths: list[str]
    urdf_paths: list[str]


class EgoReconMultiLoader(EgoReconDatasetLoader):
    """Stock ego_recon loader with K independent rigid objects (hands untouched)."""

    def list_sequences(self, args: Any) -> list[SequenceInfo]:
        root = Path(args.dataset_root)
        man = json.loads((root / "manifest.json").read_text())
        names = man["objects"]
        for n in names:
            if make_usd_safe(n) != n:
                raise ValueError(f"object name {n!r} is not USD-safe; the packer needs it verbatim")
        src = MultiSource(root / "result.npz", names, [man["assets"][n]["mesh"] for n in names],
                          [man["assets"][n]["urdf"] for n in names])
        return [SequenceInfo(sequence_id=args.sequence_name, raw_motion_file=str(src.npz_path),
                             object_name=args.sequence_name, object_body_names=names, source=src)]

    def _scene_align(self, sequence_info: SequenceInfo) -> tuple[np.ndarray, np.ndarray]:
        """The bundle is gravity-aligned already: keep its rotation, centre the frame-0 object
        geometry in xy and put its lowest point at z=TABLE_HEIGHT (the table top)."""
        sid = sequence_info.sequence_id
        if sid in self._align_cache:
            return self._align_cache[sid]
        src: MultiSource = sequence_info.source
        with np.load(src.npz_path) as npz:
            T0 = npz["object_to_world_transform"][:, 0].astype(np.float64)
        pts = []
        for k, path in enumerate(src.mesh_paths):
            v = np.asarray(trimesh.load(path, force="mesh").vertices, dtype=np.float64)
            pts.append(v @ T0[k, :3, :3].T + T0[k, :3, 3])
        pts = np.concatenate(pts)
        t = np.array([-pts[:, 0].mean(), -pts[:, 1].mean(), -pts[:, 2].min() + TABLE_HEIGHT])
        self._align_cache[sid] = (np.eye(3), t)
        return np.eye(3), t

    def load_mano_data(self, sequence_info: SequenceInfo, device: torch.device) -> dict[str, Any]:
        # The parent reads only camera + hand keys from npz_path and the object scale.
        sequence_info.source.object_scale = 1.0
        return super().load_mano_data(sequence_info, device)

    def load_object_data(self, sequence_info: SequenceInfo) -> dict[str, Any]:
        src: MultiSource = sequence_info.source
        with np.load(src.npz_path) as npz:
            poses_all = npz["object_to_world_transform"].astype(np.float64)  # (K, N, 4, 4)
        R, t = self._scene_align(sequence_info)
        out = {}
        for k, name in enumerate(src.names):
            aligned = poses_all[k].copy()
            aligned[:, :3, :3] = np.einsum("ij,njk->nik", R, aligned[:, :3, :3])
            aligned[:, :3, 3] = aligned[:, :3, 3] @ R.T + t
            root_pos, root_aa = poses_to_root_position_and_axis_angle(aligned)
            out[name] = (aligned, root_pos, root_aa, None)
        return out

    def load_object_meshes(self, sequence_info: SequenceInfo, device: torch.device):
        src: MultiSource = sequence_info.source
        return load_meshes_to_device(dict(zip(src.names, src.mesh_paths)), device, vertex_scale=1.0)

    def get_fps(self) -> float:
        return FPS

    def get_object_mesh_paths(self, sequence_info: SequenceInfo) -> list[str]:
        return list(sequence_info.source.mesh_paths)

    def get_object_urdf_paths(self, sequence_info: SequenceInfo) -> list[str]:
        return list(sequence_info.source.urdf_paths)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("public", "evaluation"), required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    cfg = json.loads((ROOT / "config/ref_frames.json").read_text())
    ref = int(cfg[a.split].get(str(a.episode), 0))
    suffix = f"_ref{ref}" if ref else ""
    hand_ref = cfg.get("hands", {}).get(a.split, {}).get(str(a.episode))
    hand_suffix = (f"_ref{hand_ref}" if hand_ref else "") if hand_ref is not None else None
    ep_dir = (ROOT / "recon").resolve() / a.split / f"episode_{a.episode:06d}"
    seq = f"t3_{a.split}_{a.episode:06d}"
    merged = (ROOT / "motion").resolve() / "merged" / seq
    build_merged_bundle(ep_dir, suffix, merged, hand_suffix)

    parser = argparse.ArgumentParser()
    DatasetLoaderBase.add_common_args(parser, dataset_root=merged, object_model_root=merged / "assets",
                                      mesh_dir=merged / "assets", output_dir=(ROOT / "motion").resolve() / "loaded")
    parser.add_argument("--sequence_name", default=seq)
    args = parser.parse_args(["--save", "--device", a.device, "--mano_model_dir", str(MANO_DIR)])
    EgoReconMultiLoader().run(args)


if __name__ == "__main__":
    main()
