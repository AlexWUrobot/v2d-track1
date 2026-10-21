"""Score a Track 1 episode's object track without ground truth: silhouette IoU against the SAM2 object mask
(the converter's own measure) and the number of real flips (rotation jumps > 20 deg that move the posed surface).

    python object_pose_audit.py --npz <episode.npz> --refined <refined.pth> --masks <sam2_masks dir> [--stride 3]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cari4d_to_v2d_track1 import silhouette_iou  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--npz", type=Path, required=True)
ap.add_argument("--refined", type=Path, required=True)
ap.add_argument("--masks", type=Path, required=True)
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--label", default="")
a = ap.parse_args()

d = np.load(a.npz)
R, t = d["object_rotation"], d["object_translation"]
mesh = trimesh.load(str(a.npz).replace(".npz", "_object.glb"), force="mesh")
points = np.asarray(mesh.sample(3000, seed=0) if "seed" in mesh.sample.__code__.co_varnames else mesh.sample(3000))
K = np.asarray(torch.load(a.refined, map_location="cpu", weights_only=False)["observations"]["K_full"], np.float64)

ious = []
for i in range(0, len(R), a.stride):
    mo = np.asarray(Image.open(a.masks / "1" / f"{i:06d}.png")) > 0
    if mo.sum() < 500:   # object hidden or out of frame: no evidence either way
        continue
    mh = np.asarray(Image.open(a.masks / "0" / f"{i:06d}.png")) > 0
    ious.append(silhouette_iou(points, R[i], t[i], K[i], mo, mh))
ious = np.array(ious)

P = points - points.mean(0)
rel = np.einsum("tij,tkj->tik", R[1:], R[:-1])
ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
real = 0
for s in np.flatnonzero(ang > 20):
    A, B = P @ R[s].T, P @ R[s + 1].T
    if 50 * (cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean()) > 1.0:
        real += 1
print(f"{a.label:28s} IoU mean {ious.mean():.3f}  median {np.median(ious):.3f}  frames<0.3 {np.mean(ious < 0.3):.1%}  "
      f"(n={len(ious)})  jumps>20deg {int((ang > 20).sum())}  real_flips {real}")
