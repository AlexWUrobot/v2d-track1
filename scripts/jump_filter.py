"""Reject physically implausible pose jumps (FoundationPose flips under occlusion) and interpolate.

No object in the public ground truth moves more than 4 deg or 3.4 cm between frames, but under
heavy occlusion (a cup stacked inside another and gripped) FoundationPose can flip by ~160 deg
and only flip back once the object is visible again. The trajectory is cut at every jump larger
than (max_rot_deg, max_trans_m); the piece containing the reference frame is trusted, and pieces
are accepted outward from it only if they start within a gap-scaled tolerance of the last
trusted pose. Rejected frames are interpolated (slerp + linear) between trusted neighbours, or
held at the nearest trusted pose at the ends.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _rot_deg(a: Rotation, b: Rotation) -> float:
    return float(np.degrees((a * b.inv()).magnitude()))


def jump_filter(poses: np.ndarray, ref_frame: int, max_rot_deg: float = 20.0, max_trans_m: float = 0.05,
                tol_rot_deg: float = 30.0, tol_trans_m: float = 0.05,
                rate_rot_deg: float = 1.0, rate_trans_m: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """poses: (T, 7) [x, y, z, qx, qy, qz, qw]. Returns (filtered poses, trusted mask)."""
    T = len(poses)
    rots = Rotation.from_quat(poses[:, 3:])
    pos = poses[:, :3]
    step_rot = np.degrees((rots[1:] * rots[:-1].inv()).magnitude())
    step_pos = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    cuts = np.where((step_rot > max_rot_deg) | (step_pos > max_trans_m))[0] + 1
    bounds = [0, *cuts.tolist(), T]
    pieces = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    ref_piece = next(i for i, (s, e) in enumerate(pieces) if s <= ref_frame < e)

    trusted = np.zeros(T, dtype=bool)
    s, e = pieces[ref_piece]
    trusted[s:e] = True

    def accept(direction: int) -> None:
        last = pieces[ref_piece][1] - 1 if direction > 0 else pieces[ref_piece][0]
        idx = ref_piece + direction
        while 0 <= idx < len(pieces):
            s, e = pieces[idx]
            first = s if direction > 0 else e - 1
            gap = abs(first - last)
            ok = (_rot_deg(rots[first], rots[last]) <= tol_rot_deg + rate_rot_deg * gap
                  and np.linalg.norm(pos[first] - pos[last]) <= tol_trans_m + rate_trans_m * gap)
            if ok:
                trusted[s:e] = True
                last = e - 1 if direction > 0 else s
            idx += direction

    accept(+1)
    accept(-1)
    return _interpolate(poses, rots, pos, trusted), trusted


# 180-degree turns about the scan frame's principal axes (x, y, z): the pose ambiguities of a
# near-symmetric object, e.g. a spoon flipped about its long axis keeps its silhouette.
PRINCIPAL_FLIPS = tuple(Rotation.from_rotvec(np.pi * np.eye(3)[i]) for i in range(3))


def jump_filter_symmetric(poses: np.ndarray, ref_frame: int, max_rot_deg: float = 20.0,
                          max_trans_m: float = 0.05, tol_rot_deg: float = 30.0, tol_trans_m: float = 0.05,
                          rate_rot_deg: float = 1.0, rate_trans_m: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """jump_filter that also accepts a piece after re-flipping it by a principal-axis 180° turn.

    A one-frame change of ~180 deg about a principal axis is physically impossible for a
    hand-held object (it would be ~3600 deg/s), so it is read as an estimator flip: the piece is
    right-multiplied by the flip that makes it continue the last trusted pose. Pieces that
    no flip makes continuous are interpolated as in jump_filter.
    """
    T = len(poses)
    poses = poses.copy()
    rots = Rotation.from_quat(poses[:, 3:])
    pos = poses[:, :3]
    step_rot = np.degrees((rots[1:] * rots[:-1].inv()).magnitude())
    step_pos = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    cuts = np.where((step_rot > max_rot_deg) | (step_pos > max_trans_m))[0] + 1
    bounds = [0, *cuts.tolist(), T]
    pieces = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    ref_piece = next(i for i, (s, e) in enumerate(pieces) if s <= ref_frame < e)
    trusted = np.zeros(T, dtype=bool)
    s, e = pieces[ref_piece]
    trusted[s:e] = True
    candidates = (Rotation.identity(), *PRINCIPAL_FLIPS)

    def accept(direction: int) -> None:
        nonlocal rots
        last = pieces[ref_piece][1] - 1 if direction > 0 else pieces[ref_piece][0]
        idx = ref_piece + direction
        while 0 <= idx < len(pieces):
            s, e = pieces[idx]
            first = s if direction > 0 else e - 1
            gap = abs(first - last)
            if np.linalg.norm(pos[first] - pos[last]) <= tol_trans_m + rate_trans_m * gap:
                errs = [_rot_deg(rots[first] * c, rots[last]) for c in candidates]
                best = int(np.argmin(errs))
                if errs[best] <= tol_rot_deg + rate_rot_deg * gap:
                    if best:
                        rots_list = rots.as_quat()
                        rots_list[s:e] = (rots[s:e] * candidates[best]).as_quat()
                        rots = Rotation.from_quat(rots_list)
                    trusted[s:e] = True
                    last = e - 1 if direction > 0 else s
            idx += direction

    accept(+1)
    accept(-1)
    poses[:, 3:] = rots.as_quat()
    return _interpolate(poses, rots, pos, trusted), trusted


def _interpolate(poses: np.ndarray, rots: Rotation, pos: np.ndarray, trusted: np.ndarray) -> np.ndarray:

    out = poses.copy()
    good = np.where(trusted)[0]
    for t in np.where(~trusted)[0]:
        before, after = good[good < t], good[good > t]
        if len(before) and len(after):
            a, b = before[-1], after[0]
            w = (t - a) / (b - a)
            out[t, :3] = (1 - w) * pos[a] + w * pos[b]
            out[t, 3:] = Slerp([0, 1], Rotation.from_quat([poses[a, 3:], poses[b, 3:]]))([w]).as_quat()[0]
        else:
            n = before[-1] if len(before) else after[0]
            out[t] = poses[n]
    return out
