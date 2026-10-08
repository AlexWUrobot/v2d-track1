"""Re-run only FoundationPose tracking for one object run with different tracker settings.

Writes <run>/poses_<variant>/ next to the pipeline's poses/, reusing the run's video, depth,
SAM2 mask, intrinsics and mesh, so variants can be compared (scripts/extract_traj.py --poses).

Variants:
  rr50  re-register from scratch when the render/mask IoU drops below 0.5 (pipeline: 0.3)
  pf20  particle filter, 20 hypotheses weighted by FoundationPose score and mask IoU

    python scripts/fp_retrack.py --run recon/evaluation/episode_000035/wooden_spoon --variant pf20
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECON_REPO = ROOT.parent / "video_to_data/reconstruction"
VARIANTS = {
    "rr50": {"reregister_iou_thresh": 0.5},
    "pf20": {"n_particles": 20, "particle_mask_iou_weight": 1.0},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="Object run dir (recon/<split>/episode_X/<object>[_refN]).")
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--reference_frame", type=int, default=0)
    args = ap.parse_args()

    run = args.run.resolve()
    obj_id = json.loads((run / "object_track.json").read_text())["object_id"]
    mesh = run / "provided_mesh_scaled.obj"
    if not mesh.exists():
        mesh = run / "mesh_scaled.obj"
    if not mesh.exists():  # provided mesh with --skip_object_scale_estimation: the pipeline tracks the OBJ itself
        manifest = json.loads((run.parent / "episode.json").read_text())
        name = run.name.split("_ref")[0]
        mesh = Path(next(o["mesh"] for o in manifest["objects"] if o["name"] == name))
    out = run / f"poses_{args.variant}"
    kwargs = {
        "video_path": str(run / "anycalib/undistorted.mp4"),
        "depth_folder": str(run / "depth"),
        "masks_folder": str(run / "masks" / str(obj_id)),
        "camera_intrinsics_path": str(run / "intrinsics_stable.json"),
        "mesh_path": str(mesh),
        "poses_dir": str(out),
        "weights_dir": "data/weights/foundation_pose",
        "reference_frame": args.reference_frame,
        "mask_depth": True,
        "dev": True,
        **VARIANTS[args.variant],
    }
    code = ("from v2d.foundation_pose.docker.run_video_to_poses import run_video_to_poses as r;"
            f"r(**{kwargs!r})")
    env = {**os.environ, "V2D_FOUNDATION_POSE_BACKEND": "nvlabs_pytorch"}
    subprocess.run([str(RECON_REPO / ".venv/bin/python"), "-c", code], cwd=RECON_REPO, check=True, env=env)
    print(f"wrote {len(list(out.glob('*.json')))} poses -> {out}")


if __name__ == "__main__":
    main()
