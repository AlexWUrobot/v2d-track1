"""Fuse ego stereo depth into the reconstruction's per-frame depth for ego_cam_a.

MoGe's single-image depth changes scale from frame to frame, which moves resting objects by
several cm and roughly doubles the depth-axis motion of a hand-held object. The ego rig's mono
pair (ego_cam_c left, ego_cam_b right, 75 mm) gives metric depth with a constant scale:

  1. rectify the pair (StereoRig, with the fitted row correction) and run SGBM;
  2. move the points into ego_cam_a with cam_a_T_cam_c from config/ego_rig.json and z-buffer
     them into the undistorted ego_cam_a image (pinhole K, since prep undistorts with K);
  3. fill holes with MoGe depth scaled per frame to the stereo depth (median ratio).

Reads <shared>/depth_moge/ (MoGe run by this script if missing), writes <shared>/depth/,
<shared>/intrinsics/ and <shared>/intrinsics_stable.json in the pipeline's formats, and a
per-frame report <shared>/stereo_depth.json.

    python scripts/stereo_depth.py --split public --episode 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ego_stereo import StereoRig

ROOT = Path(__file__).resolve().parent.parent
RECON_REPO = ROOT.parent / "video_to_data/reconstruction"


def decode_depth(path: Path) -> np.ndarray:
    inv = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float64)
    with np.errstate(divide="ignore"):
        d = 65535.0 / inv - 1.0
    d[inv == 0] = np.nan
    return d


def encode_depth(depth: np.ndarray, path: Path) -> None:
    d = np.nan_to_num(depth, nan=np.inf)
    inv = np.clip(65535.0 / (d + 1.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(str(path), inv)


def read_frames(video: Path, grey: bool = True):
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if grey else f


def splat(points_a: np.ndarray, K: np.ndarray, W: int, H: int) -> np.ndarray:
    """z-buffer points in cam_a coordinates into an HxW depth image (NaN = empty)."""
    z = points_a[:, 2]
    ok = z > 0.05
    u = np.round(points_a[ok, 0] / z[ok] * K[0, 0] + K[0, 2]).astype(np.int64)
    v = np.round(points_a[ok, 1] / z[ok] * K[1, 1] + K[1, 2]).astype(np.int64)
    zz = z[ok]
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    flat = np.full(W * H, np.inf)
    np.minimum.at(flat, v[inb] * W + u[inb], zz[inb])
    depth = flat.reshape(H, W)
    # The pair is 1280 wide and cam_a 2028: close the pinholes between splatted samples.
    filled = cv2.erode(np.where(np.isfinite(depth), depth, 1e6).astype(np.float32), np.ones((3, 3), np.uint8))
    hole = ~np.isfinite(depth) & (filled < 1e5)
    depth[hole] = filled[hole]
    depth[~np.isfinite(depth)] = np.nan
    return depth


def run_moge(video: Path, intrinsics: Path, depth_dir: Path, intr_dir: Path) -> None:
    code = (
        "from v2d.moge.docker.run_video_to_depth import run_video_to_depth as r;"
        f"r(video_path={str(video)!r}, depth_folder={str(depth_dir)!r}, intrinsics_folder={str(intr_dir)!r},"
        f"weights_path='data/weights/moge', input_intrinsics_path={str(intrinsics)!r}, dev=True)"
    )
    subprocess.run([str(RECON_REPO / ".venv/bin/python"), "-c", code], cwd=RECON_REPO, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("public", "evaluation"), required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--max_depth", type=float, default=3.0, help="Stereo beyond this is dropped (m).")
    args = ap.parse_args()

    ep_dir = (ROOT / "recon").resolve() / args.split / f"episode_{args.episode:06d}"
    shared = ep_dir / "shared"
    intr = json.loads((shared / "anycalib/undistorted_intrinsics.json").read_text())
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    W, H = intr["width"], intr["height"]

    moge_dir, moge_intr = shared / "depth_moge", shared / "intrinsics_moge"
    if not any(moge_dir.glob("*.png")):
        run_moge(shared / "anycalib/undistorted.mp4", shared / "anycalib/undistorted_intrinsics.json", moge_dir, moge_intr)

    rig_cfg = json.loads((ROOT / "config/ego_rig.json").read_text())
    a_T_c = np.array(rig_cfg["cam_a_T_cam_c"])
    rig = StereoRig.load()
    rig.dy_coef = np.array(rig_cfg["stereo_dy_coef"])
    P = rig.P1
    rect_to_c = rig.R1.T

    vids = ROOT / "data" / args.split / "videos/chunk-000"
    name = f"episode_{args.episode:06d}.mp4"
    left = read_frames(vids / "observation.images.ego_cam_c" / name)
    right = read_frames(vids / "observation.images.ego_cam_b" / name)

    out_depth, out_intr = shared / "depth", shared / "intrinsics"
    out_depth.mkdir(exist_ok=True)
    out_intr.mkdir(exist_ok=True)
    moge_files = sorted(moge_dir.glob("*.png"))
    report = []
    for t, (l, r) in enumerate(zip(left, right)):
        a, b = rig.rectify(l, r)
        z = rig.depth(rig.disparity(a, b))
        z[z > args.max_depth] = np.nan
        ys, xs = np.where(np.isfinite(z))
        zz = z[ys, xs]
        pts_rect = np.stack([(xs - P[0, 2]) * zz / P[0, 0], (ys - P[1, 2]) * zz / P[1, 1], zz], axis=1)
        pts_a = (pts_rect @ rect_to_c.T) @ a_T_c[:3, :3].T + a_T_c[:3, 3]
        stereo = splat(pts_a, K, W, H)

        moge = decode_depth(moge_files[t])
        both = np.isfinite(stereo) & np.isfinite(moge) & (moge > 0)
        scale = float(np.median(stereo[both] / moge[both])) if both.sum() > 1000 else 1.0
        fused = np.where(np.isfinite(stereo), stereo, moge * scale)
        encode_depth(fused, out_depth / f"{t:06d}.png")
        (out_intr / f"{t:06d}.json").write_text(json.dumps(intr, indent=4))
        report.append({"frame": t, "stereo_coverage": round(float(np.isfinite(stereo).mean()), 4),
                       "moge_scale": round(scale, 4)})
    (shared / "intrinsics_stable.json").write_text(json.dumps(intr, indent=4))
    (shared / "stereo_depth.json").write_text(json.dumps(report))
    scales = np.array([r["moge_scale"] for r in report])
    cov = np.array([r["stereo_coverage"] for r in report])
    print(f"{len(report)} frames: stereo coverage {cov.mean():.2f}, MoGe scale median {np.median(scales):.3f} "
          f"(5-95%: {np.percentile(scales, 5):.3f}-{np.percentile(scales, 95):.3f})")


if __name__ == "__main__":
    main()
