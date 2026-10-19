"""Fit the floor in a CARI4D episode's metric depth and map it onto the released ground plane.

The Track 2 world frame is the exo camera's frame up to a small offset (checked against Tier 2), and
every episode releases its floor as a plane in that frame. CARI4D's metric scale comes from the human
body and runs a few percent off. Matching the reconstructed floor to the released one gives
    x_world = s * Q @ x_cam + c
with s fixing the scale (released camera height / reconstructed camera height), Q the minimal rotation
taking the reconstructed floor normal onto the released one, and c the remaining shift along the normal.

    python scripts/floor_align.py --episode-dir <reconstruction>/data/track2_tier3/ep000 \
        --ground-plane <tier>/ground_plane/<sequence>.json --out ep000_floor.json
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

CAMERA = "front_stereo_camera_left"


def depth_frame(h5: h5py.File, i: int) -> np.ndarray:
    payload = np.asarray(h5[f"aligned/{CAMERA}"][i])
    return np.asarray(Image.open(io.BytesIO(payload.tobytes())), dtype=np.float32) / 1000.0


def floor_points(depth: np.ndarray, K: np.ndarray, keep: np.ndarray, stride: int = 4) -> np.ndarray:
    H, W = depth.shape
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[::stride, ::stride]
    ok = keep[::stride, ::stride] & (z > 0.3) & (z < 12.0) & (v > H * 0.55)  # floor fills the lower image
    x = (u[ok] - K[0, 2]) * z[ok] / K[0, 0]
    y = (v[ok] - K[1, 2]) * z[ok] / K[1, 1]
    return np.stack([x, y, z[ok]], axis=1)


def ransac_plane(points: np.ndarray, iters: int = 400, tol: float = 0.02, seed: int = 0) -> tuple[np.ndarray, float]:
    """Plane n.x + d = 0 with n pointing like the released planes (camera -Y, i.e. up)."""
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[1]) < 0.8:          # floors are near horizontal: normal close to the camera's Y axis
            continue
        count = int((np.abs(points @ n - n @ a) < tol).sum())
        if count > best_count:
            best, best_count = (n, -n @ a), count
    n, d = best
    inliers = points[np.abs(points @ n + d) < tol]
    centre = inliers.mean(0)
    n = np.linalg.svd(inliers - centre, full_matrices=False)[2][-1]  # least-squares refit on inliers
    d = -n @ centre
    if n[1] > 0:
        n, d = -n, -d
    return n, float(d)


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v, c = np.cross(a, b), float(a @ b)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode-dir", type=Path, required=True)
    ap.add_argument("--ground-plane", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=12, help="frames sampled across the clip")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    seq = next((args.episode_dir / "cari4d").iterdir())
    depth_dir = seq / "depth" / "moge2"
    K_all = pickle.load(open(depth_dir / "intrinsics.pkl", "rb"))
    Ks = np.asarray(K_all["per_frame_intrinsics"], dtype=np.float64)  # (T, 3, 3) MoGe intrinsics
    masks = args.episode_dir / "sam2_masks"
    with h5py.File(depth_dir / "aligned.h5", "r") as h5:
        T = len(h5[f"aligned/{CAMERA}"])
        pts = []
        for i in np.linspace(0, T - 1, args.frames).round().astype(int):
            depth = depth_frame(h5, i)
            keep = np.ones(depth.shape, bool)
            for obj in ("0", "1"):                      # drop the person and the object
                m = masks / obj / f"{i:06d}.png"
                if m.exists():
                    keep &= np.asarray(Image.open(m)) == 0
            pts.append(floor_points(depth, Ks[min(i, len(Ks) - 1)], keep))
    n_cam, d_cam = ransac_plane(np.concatenate(pts))

    plane = json.loads(args.ground_plane.read_text())["plane"]
    n_world, d_world = np.asarray(plane[:3], float), float(plane[3])
    if n_world[1] > 0:
        n_world, d_world = -n_world, -d_world
    s = d_world / d_cam                                  # camera height ratio: released / reconstructed
    Q = rotation_between(n_cam, n_world)
    # after scaling and rotating, the floor is n_world.x + s*d_cam = 0 already; no shift is needed
    c = np.zeros(3)
    out = {"scale": s, "rotation": Q.tolist(), "translation": c.tolist(),
           "floor_camera": {"normal": n_cam.tolist(), "offset": d_cam},
           "floor_world": {"normal": n_world.tolist(), "offset": d_world},
           "tilt_correction_deg": float(np.degrees(np.arccos(np.clip(n_cam @ n_world, -1, 1))))}
    args.out.write_text(json.dumps(out, indent=1))
    print(f"camera height: reconstructed {d_cam:.3f} m, released {d_world:.3f} m -> scale {s:.4f}; "
          f"tilt correction {out['tilt_correction_deg']:.2f} deg")


if __name__ == "__main__":
    main()
