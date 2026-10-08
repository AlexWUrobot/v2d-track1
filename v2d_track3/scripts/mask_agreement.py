"""Per-frame agreement between a tracked object pose and its SAM2 mask.

Projects mesh surface samples with the object-to-camera pose and intrinsics, and reports
  precision: fraction of visible-side samples landing inside the (dilated) mask, and
  recall: fraction of mask pixels within reach of a projected sample.
Their harmonic mean F is a cheap silhouette IoU proxy (no renderer): a lost or misplaced pose
gives F near 0, a good one near 1. Used to choose between tracking passes frame by frame.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh


def mask_f_scores(mesh: trimesh.Trimesh, o2c: np.ndarray, K: np.ndarray, mask_dir: Path,
                  samples: int = 3000, dilate_px: int = 9, stride: int = 1) -> np.ndarray:
    """(T,) F score per frame (NaN where the mask is empty or the frame was skipped)."""
    pts, face_idx = trimesh.sample.sample_surface(mesh, samples, seed=0)
    normals = mesh.face_normals[face_idx]
    files = sorted(mask_dir.glob("*.png"))
    out = np.full(len(files), np.nan)
    kernel = np.ones((dilate_px, dilate_px), np.uint8)
    for t in range(0, len(files), stride):
        m = cv2.imread(str(files[t]), cv2.IMREAD_GRAYSCALE) > 0
        if m.sum() < 50:
            continue
        R, tr = o2c[t, :3, :3], o2c[t, :3, 3]
        P = pts @ R.T + tr
        front = ((normals @ R.T) * P).sum(axis=1) < 0  # facing the camera
        P = P[front & (P[:, 2] > 0.05)]
        if len(P) == 0:
            out[t] = 0.0
            continue
        uv = (P @ K.T)[:, :2] / P[:, 2:3]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        H, W = m.shape
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        md = cv2.dilate(m.astype(np.uint8), kernel) > 0
        precision = float(md[v[inb], u[inb]].sum()) / max(len(P), 1)
        proj = np.zeros_like(m, dtype=np.uint8)
        proj[v[inb], u[inb]] = 1
        reach = cv2.dilate(proj, np.ones((25, 25), np.uint8)) > 0
        recall = float((reach & m).sum()) / float(m.sum())
        out[t] = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return out
