"""Prepare one Track 3 episode for run_ego_reconstruction.py.

Undistorts ego_cam_a with its factory calibration and writes the result into the
pipeline's AnyCalib cache slots, so `--undistort` reuses it and MoGe runs with the
true intrinsics instead of estimating them. Also exports each object's scanned
mesh to a textured OBJ for `--object_mesh` (public split only: evaluation episodes must not use
public scans, so their objects are reconstructed from the video by SAM3D).

The ego device is mounted upside down (rotation_deg=180) and the released clips are
upright, but the calibration already matches the released images: used as given, it
rectifies the ego stereo pair and fits PnP between ego_cam_a and stereo depth best
(1.87 px vs 2.12 px mirrored, translation within 0.1 mm of the factory extrinsic).
`rotated_calibration(..., mirror=True)` keeps the mirrored variant for comparison.

    python scripts/prep_episode.py --split public --episode 0
    python scripts/prep_episode.py --split evaluation --episode 1
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KIT = ROOT.parent / "v2d_submission_kit"
CAMERA = "ego_cam_a"
# Sign of each OpenCV 14-coefficient term under a 180-degree image rotation.
ROT180_DIST_SIGN = np.array([1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1], dtype=float)


def rotated_calibration(cam: dict, mirror: bool = False) -> tuple[np.ndarray, np.ndarray, int, int]:
    K = np.array(cam["intrinsic_matrix"], dtype=float)
    D = np.array(cam["distortion_coefficients"], dtype=float)
    W, H = cam["resolution"]
    if mirror and cam.get("rotation_deg", 0) == 180:
        K = K.copy()
        K[0, 2] = W - 1 - K[0, 2]
        K[1, 2] = H - 1 - K[1, 2]
        D = D * ROT180_DIST_SIGN
    return K, D, W, H


def episode_objects(split: str, episode: int) -> list[str]:
    if split == "public":
        path = DATA / "public/data/chunk-000" / f"episode_{episode:06d}.parquet"
        return json.loads(pq.read_schema(path).metadata[b"objects"])
    roster = json.loads((KIT / "data/track_3_evaluation_objects.json").read_text())["episodes"]
    return roster[str(episode)]


def intrinsics_dict(K: np.ndarray, W: int, H: int) -> dict:
    return {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "width": W, "height": H}


def undistort_video(src: Path, dst: Path, K: np.ndarray, D: np.ndarray, W: int, H: int) -> int:
    # Keep K as the output camera: same focal length and resolution, corners slightly cropped.
    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    tmp = dst.with_suffix(".tmp.mp4")
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(tmp)],
        stdin=subprocess.PIPE,
    )
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        enc.stdin.write(cv2.remap(frame, map1, map2, cv2.INTER_LINEAR).tobytes())
        n += 1
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed encoding {dst}")
    tmp.rename(dst)
    return n


def export_mesh(name: str, out_dir: Path) -> Path | None:
    """Scanned GLB -> textured OBJ (metres, scan frame). None when no scan is public."""
    mesh_dir = DATA / "public/mesh" / name
    src = mesh_dir / f"{name}.glb"
    if not src.exists():
        src = mesh_dir / f"{name}_visual.glb"
    if not src.exists():
        return None
    dst = out_dir / name / f"{name}.obj"
    if not dst.exists():
        import trimesh

        dst.parent.mkdir(parents=True, exist_ok=True)
        trimesh.load(src, force="mesh").export(dst)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("public", "evaluation"), required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out_root", type=Path, default=ROOT / "recon")
    args = ap.parse_args()

    ep_dir = args.out_root / args.split / f"episode_{args.episode:06d}"
    shared = ep_dir / "shared"
    calib_dir = shared / "anycalib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    cam = json.loads((DATA / "public/meta/camera_calibration.json").read_text())["cameras"][CAMERA]
    K, D, W, H = rotated_calibration(cam)
    video = DATA / args.split / "videos/chunk-000" / f"observation.images.{CAMERA}" / f"episode_{args.episode:06d}.mp4"
    undistorted = calib_dir / "undistorted.mp4"
    stale = (calib_dir / "undistorted_intrinsics.json").exists() and abs(
        json.loads((calib_dir / "undistorted_intrinsics.json").read_text())["cx"] - K[0, 2]) > 1e-3
    if stale:
        print(f"intrinsics changed; re-undistorting {undistorted}")
    if stale or not undistorted.exists():
        n = undistort_video(video, undistorted, K, D, W, H)
        print(f"undistorted {n} frames -> {undistorted}")
    intr = intrinsics_dict(K, W, H)
    (calib_dir / "intrinsics.json").write_text(json.dumps(intr, indent=4))
    (calib_dir / "undistorted_intrinsics.json").write_text(json.dumps(intr, indent=4))
    (calib_dir / "distortion.json").write_text(json.dumps({"model": "opencv", "params": D.tolist()}, indent=4))

    prompts = json.loads((ROOT / "config/objects.json").read_text())["prompts"]
    objects = []
    for name in episode_objects(args.split, args.episode):
        # Challenge rule: an evaluation submission must not depend on the public split, so evaluation
        # episodes never get a public scan; every object is reconstructed from its own video (SAM3D).
        mesh = export_mesh(name, args.out_root / "meshes") if args.split == "public" else None
        objects.append({"name": name, "prompt": prompts[name], "mesh": str(mesh) if mesh else None})
    manifest = {"split": args.split, "episode": args.episode, "video": str(video),
                "camera": CAMERA, "intrinsics": intr, "objects": objects}
    (ep_dir / "episode.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
