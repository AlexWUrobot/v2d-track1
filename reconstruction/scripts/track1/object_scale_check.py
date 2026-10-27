"""Check an object mesh's metric scale against CARI4D's person-scaled depth (runs inside the v2d_cari4d image).

The mesh is scaled once from single-frame MoGe depth, which can be far off for a small object seen edge-on
(V2D Track 1 black pan: 1.5x too large). CARI4D's aligned depth is scaled to the reconstructed person instead.
On frames where FoundationPose's silhouette matches the object mask (IoU >= 0.5), compare the median aligned
depth inside the visible object mask with the median depth of the mesh's camera-facing surface at the tracked
pose. A mesh that is k times too large is placed about k times too far away, so the median ratio over frames is
the scale correction (1.0 = consistent). Only frames where the object mask is solid (fills at least MIN_FILL of
its bounding box) count: the depth inside a thin outline such as a hula hoop mixes in the floor behind it
(hoop masks fill 0.20-0.25 of their box and read 1.26 there; pan, iron, roller and block masks fill 0.69-0.84).

    python scripts/track1/object_scale_check.py --episode_dir data/track1/ep014 --out scale.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import trimesh

sys.path.insert(0, "/workspace/v2d_cari4d/lib/cari4d")
from prep.mhr_depth_h5 import decode_depth_png_uint16  # noqa: E402

MIN_FILL = 0.5


def episode_scale_ratio(episode_dir: Path, sample_frames: int = 40) -> dict:
    seq = next((episode_dir / "cari4d").iterdir()).name
    W = episode_dir / "cari4d" / seq
    fp = pickle.load(open(W / "foundationpose" / f"{seq}.pkl", "rb"))
    n = len(fp["frames"])
    poses = np.asarray(fp["fp_poses_cam"], np.float64).reshape(n, -1, 4, 4)[:, 0]
    g = lambda k: np.asarray(fp[k], float).reshape(n, -1)[:, 0]
    iou, observed = g("fp_selected_iou"), g("fp_observed_visible_pixels")
    mesh = trimesh.load(W / "export" / seq / "object_mesh" / "output_aligned.glb", force="mesh")
    V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    h5 = h5py.File(W / "depth" / "moge2" / "aligned.h5", "r")
    depth_frames = h5["aligned"][next(iter(h5["aligned"].keys()))]

    ratios = []
    good = np.flatnonzero((np.nan_to_num(iou) >= 0.5) & (observed >= 300))
    for i in good[:: max(1, len(good) // sample_frames)]:
        depth = decode_depth_png_uint16(np.asarray(depth_frames[i])).astype(np.float32) / 1000.0
        obj = cv2.imread(str(episode_dir / "sam2_masks" / "1" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        person = cv2.imread(str(episode_dir / "sam2_masks" / "0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        ys, xs = np.nonzero(obj)
        if len(xs) == 0 or obj.sum() / ((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) < MIN_FILL:
            continue   # thin outline: depth inside the mask is mostly background
        visible = obj & ~person
        if depth.shape != visible.shape:
            visible = cv2.resize(visible.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        observed_depth = depth[visible & (depth > 0.1)]
        X, Nc = V @ poses[i, :3, :3].T + poses[i, :3, 3], N @ poses[i, :3, :3].T
        front = (Nc * -X).sum(1) > 0
        if len(observed_depth) < 50 or front.sum() < 20:
            continue
        ratios.append(float(np.median(observed_depth) / np.median(X[front, 2])))
    r = np.asarray(ratios)
    result = {"frames": int(len(r)), "ratio": float(np.median(r)) if len(r) else None,
              "iqr": [float(np.percentile(r, 25)), float(np.percentile(r, 75))] if len(r) else None}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode_dir", type=Path, required=True, help="data/track1/epNNN")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=40, help="frames sampled for the estimate")
    args = ap.parse_args()
    result = episode_scale_ratio(args.episode_dir, args.frames)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"scale check {args.episode_dir.name}: {result}")


if __name__ == "__main__":
    main()
