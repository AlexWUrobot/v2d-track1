"""Collect one episode's per-object reconstructions into a single object trajectory.

Each object is a separate run_ego_reconstruction.py run with its own SLAM world frame, so every
object is re-expressed in the camera frame of its own run and placed in the world frame of the
first object's run (same video, so the camera trajectories agree up to a world transform):

    world_T_obj = ref_world_T_cam(t) @ inv(run_world_T_cam(t)) @ run_world_T_obj(t)

Writes recon/<split>/episode_XXXXXX/traj.npz with `poses` (T, n, 7) [x, y, z, qx, qy, qz, qw],
`objects`, and `camera_to_world` (T, 4, 4) of the reference run.

    python scripts/extract_traj.py --split public --episode 0 [--bundle result_slam_gravity_aligned]
    python scripts/extract_traj.py --split public --episode 0 --intermediates [--poses poses]

--intermediates reads FoundationPose object-to-camera JSONs (poses_smoothed/ by default) and
DROID-SLAM camera-to-world JSONs (slam_poses/) directly, so objects can be scored before the
hand stages and the final bundle exist.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from jump_filter import jump_filter_symmetric as jump_filter

ROOT = Path(__file__).resolve().parent.parent
BUNDLES = ("result_slam_gravity_aligned", "result_slam", "result_gravity_aligned", "result")


def find_bundle(obj_dir: Path, preferred: str | None) -> Path:
    for name in ([preferred] if preferred else BUNDLES):
        if (obj_dir / name / "result.npz").exists():
            return obj_dir / name
    raise FileNotFoundError(f"no result bundle under {obj_dir}")


def transform_json_dir(directory: Path) -> np.ndarray:
    """Per-frame Transform3d JSONs ({rotation: wxyz, translation}) -> (T, 4, 4)."""
    files = sorted(directory.glob("*.json"))
    out = np.tile(np.eye(4), (len(files), 1, 1))
    for i, f in enumerate(files):
        d = json.loads(f.read_text())
        w, x, y, z = d["rotation"]
        out[i, :3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        out[i, :3, 3] = d["translation"]
    return out


def canonicalize_reconstructed_mesh(obj_dir: Path, name: str, ep_dir: Path) -> np.ndarray:
    """For an object without a scan: canonical_T_mesh of its SAM3D mesh (scan-style frame).

    Also writes the canonical mesh to <episode>/meshes/<name>.obj for the CD-O submission.
    """
    import trimesh
    from canonical_frame import canonicalize

    mesh = trimesh.load(obj_dir / "mesh_scaled.obj", force="mesh")
    canon, T = canonicalize(mesh)
    out = ep_dir / "meshes" / f"{name}.obj"
    out.parent.mkdir(exist_ok=True)
    canon.export(out)
    print(f"  {name}: no scan; SAM3D mesh canonicalised (extents {canon.extents.round(3)}) -> {out}")
    return T


def mask_agreement_mean(run_dir: Path, obj: dict, poses_dirname: str) -> float:
    """Mean silhouette F score of a pose variant against the run's SAM2 object mask."""
    import trimesh
    from mask_agreement import mask_f_scores

    mesh_path = Path(obj["mesh"]) if obj["mesh"] else run_dir / "mesh_scaled.obj"
    intr = json.loads((run_dir / "intrinsics_stable.json").read_text())
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    oid = str(json.loads((run_dir / "object_track.json").read_text())["object_id"])
    F = mask_f_scores(trimesh.load(mesh_path, force="mesh"), transform_json_dir(run_dir / poses_dirname), K,
                      run_dir / "masks" / oid, stride=3)
    return float(np.nanmean(F))


def load_run(obj_dir: Path, args) -> tuple[np.ndarray, np.ndarray, str]:
    """(camera_to_world, object_to_world, source label) for one object's run."""
    if args.intermediates:
        c2w = transform_json_dir(obj_dir / "slam_poses")
        o2c = transform_json_dir(obj_dir / args.poses)
        return c2w, c2w @ o2c, f"{args.poses}+slam_poses"
    bundle = find_bundle(obj_dir, args.bundle)
    npz = np.load(bundle / "result.npz")
    return npz["camera_to_world_transform"].astype(np.float64), object_to_world(npz), bundle.name


def object_to_world(npz) -> np.ndarray:
    poses = npz["object_to_world_transform"].astype(np.float64)
    scale = float(npz["object_scale"]) if "object_scale" in npz.files else 1.0
    if abs(scale - 1.0) > 1e-6:
        # The pose applies to the mesh scaled by object_scale; with a metric scan this should be 1.
        print(f"  warning: object_scale={scale:.4f} (expected 1 for a provided metric mesh)")
    return poses


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("public", "evaluation"), required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--bundle", default=None, help="Bundle dir name; default: the most processed one.")
    ap.add_argument("--intermediates", action="store_true", help="Read FoundationPose + SLAM JSONs.")
    ap.add_argument("--poses", default="poses_smoothed", help="With --intermediates: poses or poses_smoothed.")
    ap.add_argument("--out", type=Path, default=None, help="Default: <episode>/traj.npz")
    ap.add_argument("--run_suffix", default="", help="Object run dir suffix, e.g. _ref150.")
    ap.add_argument("--ref_frame", type=int, default=0, help="Frame the runs registered at (trusted by the jump filter).")
    ap.add_argument("--no_jump_filter", action="store_true", help="Keep FoundationPose flips under occlusion.")
    ap.add_argument("--auto_pf", action="store_true",
                    help="Per object, use poses_pf20/ (scripts/fp_retrack.py) when it is clearly more continuous.")
    args = ap.parse_args()

    ep_dir = ROOT / "recon" / args.split / f"episode_{args.episode:06d}"
    objects = json.loads((ep_dir / "episode.json").read_text())["objects"]
    names = [o["name"] for o in objects]

    ref_c2w = None
    poses = []
    choices = {}
    for obj in objects:
        name = obj["name"]
        run_dir = ep_dir / f"{name}{args.run_suffix}"
        variants = [args.poses]
        if args.auto_pf and args.intermediates and (run_dir / "poses_pf20").is_dir():
            variants.append("poses_pf20")
        results = {}
        for variant in variants:
            args_v = argparse.Namespace(**{**vars(args), "poses": variant})
            c2w, o2w, source = load_run(run_dir, args_v)
            if not obj["mesh"]:
                o2w = o2w @ np.linalg.inv(canonicalize_reconstructed_mesh(run_dir, name, ep_dir))
            if ref_c2w is None:
                ref_c2w = c2w
            if len(c2w) != len(ref_c2w):
                raise ValueError(f"{name}: {len(c2w)} frames, reference run has {len(ref_c2w)}")
            world = ref_c2w @ (np.linalg.inv(c2w) @ o2w)
            pose = np.concatenate([world[:, :3, 3], Rotation.from_matrix(world[:, :3, :3]).as_quat()], axis=1)
            trusted = np.ones(len(pose), dtype=bool)
            if not args.no_jump_filter:
                pose, trusted = jump_filter(pose, args.ref_frame)
            results[variant] = (pose, int((~trusted).sum()), source)
        chosen = args.poses
        if len(results) > 1:
            f_base, f_pf = (mask_agreement_mean(run_dir, obj, v) for v in (args.poses, "poses_pf20"))
            n_base, n_pf = results[args.poses][1], results["poses_pf20"][1]
            # Particle-filter tracking only when it removes clearly more implausible jumps without
            # fitting the SAM2 silhouette worse (validated on public episode 11, where it must not win).
            if n_base - n_pf >= max(20, 0.3 * n_base) and f_pf >= f_base - 0.01:
                chosen = "poses_pf20"
            print(f"  {name}: {args.poses} interp {n_base} maskF {f_base:.3f} | poses_pf20 interp {n_pf} "
                  f"maskF {f_pf:.3f} -> {chosen}")
        pose, n_interp, source = results[chosen]
        choices[name] = chosen
        print(f"{name}: {source}, {len(pose)} frames")
        if n_interp:
            print(f"  {name}: jump filter interpolated {n_interp} frames")
        poses.append(pose)

    out = args.out or ep_dir / "traj.npz"
    np.savez(out, poses=np.stack(poses, axis=1), objects=np.array(names), camera_to_world=ref_c2w,
             pose_source=np.array([choices[n] for n in names]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
