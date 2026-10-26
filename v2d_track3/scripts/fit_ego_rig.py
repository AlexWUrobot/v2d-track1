"""Fit the ego rig (cam_a_T_cam_c and the stereo row correction) from EVALUATION videos only.

The factory ego_cam_a <-> stereo extrinsic reprojects ~70 px off, so the rig is refitted from images:
SIFT matches between the rectified ego_cam_c (stereo left) frame and the ego_cam_a frame, lifted to 3D
with the pair's stereo depth, then PnP into ego_cam_a (raw calibration, i.e. the camera intrinsics the
organizers allow from camera_calibration.json). No ground truth and no public video is used.

    python scripts/fit_ego_rig.py --episodes 1 10 20 28 38 --times 3 8 --out config/ego_rig.json
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from ego_stereo import StereoRig  # noqa: E402

DATA = ROOT / "data"


def frame(split: str, ep: int, t: float, cam: str, tmp: Path) -> np.ndarray:
    out = tmp / f"{ep}_{t}_{cam}.png"
    video = DATA / split / "videos/chunk-000" / f"observation.images.ego_cam_{cam}" / f"episode_{ep:06d}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", str(video), "-frames:v", "1", str(out)], check=True)
    return cv2.imread(str(out), 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="evaluation")
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--times", type=float, nargs="+", default=[3, 8])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.split != "evaluation":
        raise SystemExit("the submitted pipeline must calibrate from evaluation videos only")

    cal = json.loads((DATA / "public/meta/camera_calibration.json").read_text())["cameras"]["ego_cam_a"]
    K, D = np.array(cal["intrinsic_matrix"]), np.array(cal["distortion_coefficients"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        views = [{c: frame(args.split, e, t, c, tmp) for c in "abc"} for e in args.episodes for t in args.times]
    rig = StereoRig.load()
    rig.fit_row_correction([(v["c"], v["b"]) for v in views])
    sift = cv2.SIFT_create(6000)
    obj, img = [], []
    for v in views:
        left, right = rig.rectify(v["c"], v["b"])
        z = rig.depth(rig.disparity(left, right))
        k1, d1 = sift.detectAndCompute(left, None)
        k2, d2 = sift.detectAndCompute(v["a"], None)
        for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2):
            if m.distance < 0.75 * n.distance:
                x, y = k1[m.queryIdx].pt
                zi = z[int(round(y)), int(round(x))]
                if np.isfinite(zi) and zi < 3:
                    P = rig.P1
                    obj.append(rig.R1.T @ np.array([(x - P[0, 2]) * zi / P[0, 0], (y - P[1, 2]) * zi / P[1, 1], zi]))
                    img.append(k2[m.trainIdx].pt)
    obj, img = np.array(obj), np.array(img)
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, D, reprojectionError=3, iterationsCount=10000, flags=cv2.SOLVEPNP_SQPNP)
    rv, tv = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], K, D, rv, tv)
    pr, _ = cv2.projectPoints(obj[inl[:, 0]], rv, tv, K, D)
    err = np.linalg.norm(pr[:, 0] - img[inl[:, 0]], axis=1)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rv)[0]
    T[:3, 3] = tv.ravel()
    args.out.write_text(json.dumps({
        "_comment": "ego rig: cam_a_T_cam_c from PnP (SIFT ego_cam_c rectified-left <-> ego_cam_a, stereo depth), raw "
                    f"calibration; row correction dy=a+bx+cy for the rectified pair. Fitted by scripts/fit_ego_rig.py on "
                    f"{args.split} episodes {args.episodes} at {args.times} s (no public video, no ground truth).",
        "cam_a_T_cam_c": T.tolist(), "reproj_median_px": float(np.median(err)), "inliers": int(len(inl)),
        "stereo_dy_coef": rig.dy_coef.tolist()}, indent=2))
    print(f"{len(obj)} correspondences, {len(inl)} inliers, reprojection median {np.median(err):.2f} px -> {args.out}")


if __name__ == "__main__":
    main()
