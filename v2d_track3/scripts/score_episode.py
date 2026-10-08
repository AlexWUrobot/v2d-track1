"""Score an object trajectory against a public Track 3 episode's ground truth.

Uses the kit's Kaggle metric functions (metric_code/track_3/AUC.py) unchanged, including the
initial-pose alignment, so numbers are comparable to the leaderboard. Two caveats:
  * AUC uses 2048 surface samples of the public scan; the host embeds its own vertex samples.
  * Reference frames where the object is not visible are filled by holding the last visible
    pose; how the host treats them is not published.

The trajectory is an .npz with `poses` (T, n_objects, 7) as [x, y, z, qx, qy, qz, qw] in any
world frame, metres, and `objects` (n_objects,) names; or a policy-evaluation parquet with the
same columns as the kit's packer reads (--rollout).

    python scripts/score_episode.py --episode 0 --traj recon/public/episode_000000/traj.npz
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import trimesh

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT.parent / "v2d_submission_kit"
DATA = ROOT / "data/public"


def load_metric_module():
    spec = importlib.util.spec_from_file_location("t3_metric", KIT / "metric_code/track_3/AUC.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_poses(episode: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(T, n, 7) xyz + quat xyzw, object names, (T, n) visibility."""
    table = pq.read_table(DATA / "data/chunk-000" / f"episode_{episode:06d}.parquet")
    names = json.loads(table.schema.metadata[b"objects"])
    rows = table.column("observation.objects").to_pylist()
    T, n = len(rows), len(names)
    poses = np.zeros((T, n, 7))
    visible = np.zeros((T, n), dtype=bool)
    for t, objs in enumerate(rows):
        for o in objs:
            i = names.index(o["name"])
            x, y, z, qw, qx, qy, qz = o["pose"]
            poses[t, i] = [x, y, z, qx, qy, qz, qw]
            visible[t, i] = o["visible"]
    for i in range(n):  # hold the last visible pose (and back-fill the first)
        idx = np.where(visible[:, i])[0]
        if len(idx) == 0:
            raise ValueError(f"{names[i]} is never visible in episode {episode}")
        fill = np.maximum.accumulate(np.where(visible[:, i], np.arange(T), -1))
        fill[fill < 0] = idx[0]
        poses[:, i] = poses[fill, i]
    return poses, names, visible


def mesh_vertices(name: str, count: int = 2048) -> np.ndarray:
    mesh_dir = DATA / "mesh" / name
    path = mesh_dir / f"{name}.glb"
    if not path.exists():
        path = mesh_dir / f"{name}_visual.glb"
    mesh = trimesh.load(path, force="mesh")
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=0)
    return np.asarray(points, dtype=np.float64)


def score(achieved: np.ndarray, reference: np.ndarray, names: list[str]) -> dict:
    """achieved/reference: (T, n, 7). Returns the five Track 3 pose metrics."""
    m = load_metric_module()
    a = m._normalise_quaternions(achieved[:, None], "achieved", ValueError)  # (T, 1 world, n, 7)
    r = m._normalise_quaternions(reference[:, None], "reference", ValueError)
    a = m._warp_to_reference_start(a, r)
    vertices = np.stack([mesh_vertices(n) for n in names])
    object_ids = np.arange(len(names))
    return {
        "AUC": m._add_auc(m._object_add(a, r, vertices)),
        "SP-SR": float(m._spider_success(a, r).mean()),
        "MP-SR": float(m._maniptrans_success(a, r, object_ids).mean()),
        "RPE_cm": m._relative_position_error_cm(a, r),
        "MPPE_cm": m._mean_per_point_error_cm(a, r),
    }


def per_object_errors(achieved: np.ndarray, reference: np.ndarray, names: list[str]) -> dict:
    m = load_metric_module()
    a = m._warp_to_reference_start(achieved[:, None], reference[:, None])[:, 0]
    pos = np.linalg.norm(a[..., :3] - reference[..., :3], axis=-1).mean(axis=0) * 100
    rot = np.degrees(m._quaternion_geodesic_angle(a[..., 3:], reference[..., 3:])).mean(axis=0)
    return {n: {"pos_cm": round(float(p), 2), "rot_deg": round(float(q), 2)} for n, p, q in zip(names, pos, rot)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--traj", type=Path, required=True)
    args = ap.parse_args()

    reference, names, _ = reference_poses(args.episode)
    data = np.load(args.traj, allow_pickle=True)
    traj_names = [str(n) for n in data["objects"]]
    achieved = data["poses"][:, [traj_names.index(n) for n in names]]
    if len(achieved) != len(reference):
        raise ValueError(f"trajectory has {len(achieved)} frames, reference {len(reference)}")
    result = {"episode": args.episode, **score(achieved, reference, names),
              "per_object": per_object_errors(achieved, reference, names)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
