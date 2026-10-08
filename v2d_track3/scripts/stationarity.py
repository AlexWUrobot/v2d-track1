"""Stationarity prior: hold an object still while no hand is touching it.

Monocular depth and symmetry flips make FoundationPose jitter by several cm on objects that are
resting on the table. A rigid object only moves when something pushes it, so:

  * contact(t) — a hand's SAM2 mask overlaps the object's mask dilated by a margin, with the
    intervals padded by a few frames on both sides;
  * every contact-free run of frames gets one pose: the median translation and the robust mean
    rotation (inliers within `inlier_deg` of the medoid) of the tracked world poses;
  * each contact run keeps its tracked motion, but is corrected by a world-frame offset that is
    interpolated between the offsets needed to meet the neighbouring still poses, so the
    trajectory has no jumps at contact start and end.

Only the reconstruction's own masks are used; no ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class PriorConfig:
    margin_px: int = 40          # object-mask dilation (in 2028-wide pixels) counted as "touching"
    min_overlap_px: int = 300    # hand pixels inside the dilated object mask to count as contact
    pad_frames: int = 5          # contact intervals grow by this much on each side
    min_still_frames: int = 3    # shorter contact-free gaps are treated as contact
    inlier_deg: float = 20.0     # rotations further than this from the segment medoid are ignored


def mask_contact(run_dir: Path, object_id: str, hand_ids: list[str], cfg: PriorConfig) -> np.ndarray:
    """(T,) bool: a hand touches the object in frame t, from the run's SAM2 masks."""
    frames = sorted((run_dir / "masks" / object_id).glob("*.png"))
    contact = np.zeros(len(frames), dtype=bool)
    if not hand_ids:
        return contact
    first = cv2.imread(str(frames[0]), cv2.IMREAD_GRAYSCALE)
    scale = first.shape[1] / 2028.0
    r = max(1, int(round(cfg.margin_px * scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for t, f in enumerate(frames):
        obj = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0
        if not obj.any():
            continue
        near = cv2.dilate(obj.astype(np.uint8), kernel) > 0
        for h in hand_ids:
            hand = cv2.imread(str(run_dir / "masks" / h / f.name), cv2.IMREAD_GRAYSCALE)
            if hand is not None and int((near & (hand > 0)).sum()) >= cfg.min_overlap_px * scale**2:
                contact[t] = True
                break
    return contact


def pad_and_fill(contact: np.ndarray, cfg: PriorConfig) -> np.ndarray:
    T = len(contact)
    out = contact.copy()
    for t in np.where(contact)[0]:
        out[max(0, t - cfg.pad_frames): t + cfg.pad_frames + 1] = True
    # Close short still gaps between contacts.
    t = 0
    while t < T:
        if not out[t]:
            s = t
            while t < T and not out[t]:
                t += 1
            if s > 0 and t < T and t - s < cfg.min_still_frames:
                out[s:t] = True
        else:
            t += 1
    return out


def runs(mask: np.ndarray) -> list[tuple[bool, int, int]]:
    """[(value, start, end_exclusive)] of consecutive equal values."""
    out, s = [], 0
    for t in range(1, len(mask) + 1):
        if t == len(mask) or mask[t] != mask[s]:
            out.append((bool(mask[s]), s, t))
            s = t
    return out


def robust_rotation(rots: Rotation, inlier_deg: float) -> Rotation:
    q = rots.as_quat()
    # Medoid: the sample with the smallest summed geodesic distance to the others.
    dots = np.clip(np.abs(q @ q.T), 0, 1)
    medoid = int(np.argmin((2 * np.arccos(dots)).sum(axis=1)))
    ang = np.degrees(2 * np.arccos(dots[medoid]))
    inliers = q[ang <= inlier_deg]
    inliers = inliers * np.sign(inliers @ q[medoid])[:, None]  # same hemisphere
    return Rotation.from_quat(inliers.mean(axis=0))


def apply_prior(o2w: np.ndarray, contact: np.ndarray, cfg: PriorConfig) -> np.ndarray:
    """o2w: (T,4,4) tracked world poses -> (T,4,4) with still segments held constant."""
    T = len(o2w)
    out = o2w.copy()
    rots = Rotation.from_matrix(o2w[:, :3, :3])
    segs = runs(contact)
    still = {}
    for i, (touching, s, e) in enumerate(segs):
        if touching:
            continue
        pose = np.eye(4)
        pose[:3, :3] = robust_rotation(rots[s:e], cfg.inlier_deg).as_matrix()
        pose[:3, 3] = np.median(o2w[s:e, :3, 3], axis=0)
        out[s:e] = pose
        still[i] = pose
    for i, (touching, s, e) in enumerate(segs):
        if not touching:
            continue
        # World-frame correction that makes the tracked pose meet the still pose at each end.
        def offset(target: np.ndarray, frame: int) -> np.ndarray:
            return target @ np.linalg.inv(o2w[frame])
        d_start = offset(still[i - 1], s) if i - 1 in still else None
        d_end = offset(still[i + 1], e - 1) if i + 1 in still else None
        if d_start is None and d_end is None:
            continue
        d_start = d_end if d_start is None else d_start
        d_end = d_start if d_end is None else d_end
        key = Rotation.from_matrix(np.stack([d_start[:3, :3], d_end[:3, :3]]))
        w = np.linspace(0.0, 1.0, e - s) if e - s > 1 else np.zeros(1)
        r = Slerp([0.0, 1.0], key)(w).as_matrix()
        tr = (1 - w)[:, None] * d_start[:3, 3] + w[:, None] * d_end[:3, 3]
        for k, t in enumerate(range(s, e)):
            d = np.eye(4)
            d[:3, :3], d[:3, 3] = r[k], tr[k]
            out[t] = d @ o2w[t]
    return out
