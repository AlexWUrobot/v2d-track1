"""Temporally smooth Track 1 episode NPZs (human MHR params and object pose) before packing.

ACC-H / ACC-O score the second difference of joints and object translation. The converter's sigma-2
smoothing leaves low-frequency jitter: adding that residual to Track 2 tier-1 ground-truth object
paths and re-smoothing gives ACC error 0.160 -> 0.080 cm at sigma 6 (0.075 at 8) while position
error also drops (2.94 -> 2.55 cm). Pose angles are unwrapped before filtering. Object rotation is
left alone by default: some tracks spin 20-70 deg/frame, and averaging quaternions across that
would invent orientations (ACC-O does not read rotation).

The root and the object's depth can take their own sigmas. On 14 Tier 1 validation episodes (kit ACC code,
from the converter's output): human root translation 6, root rotation 4, rest 4 gives ACC-H 0.1365 (one sigma
of 8: 0.1373); object depth along the camera ray 20 with sideways motion 8 gives ACC-O 0.0555 (8 for both: 0.0574).

    python scripts/track1/smooth_submission.py --src data/track1/submission_episodes \
        --out data/track1/submission_episodes_smooth_v4 --sigma-human 4 --sigma-object 6
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(x) < 3:
        return x
    return gaussian_filter1d(x.astype(np.float64), sigma, axis=0, mode="nearest").astype(x.dtype)


def smooth_depth_side(t: np.ndarray, sigma_depth: float, sigma_side: float) -> np.ndarray:
    """Smooth a camera-frame track's depth along the (slowly varying) viewing ray and its sideways part separately."""
    if sigma_depth == sigma_side:
        return smooth(t, sigma_side)
    ray = smooth(t.astype(np.float64), 24)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    depth = (t * ray).sum(1, keepdims=True)
    return (smooth(depth, sigma_depth) * ray + smooth(t - depth * ray, sigma_side)).astype(t.dtype)


def smooth_rotations(R: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(R) < 3:
        return R
    q = Rotation.from_matrix(R).as_quat()
    for t in range(1, len(q)):  # keep consecutive quaternions in the same hemisphere
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    q = smooth(q, sigma)
    return Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix().astype(R.dtype)


def accel(x: np.ndarray) -> float:
    return float(np.linalg.norm(x[:-2] - 2 * x[1:-1] + x[2:], axis=-1).mean()) if len(x) > 2 else 0.0


def smooth_episode(d: dict, sigma_human: float, sigma_rt: float, sigma_rr: float, sigma_object: float, sigma_od: float,
                   sigma_object_rot: float = 0.0) -> dict:
    """Smoothed copy of one episode's arrays (human pose with separate root sigmas, object translation and rotation)."""
    d = dict(d)
    pose = d["pose"]
    unwrapped = np.unwrap(pose.astype(np.float64), axis=0)  # only jumps > pi change; body steps are < 0.2
    smoothed = smooth(unwrapped, sigma_human)
    smoothed[:, 0:3] = smooth(unwrapped[:, 0:3], sigma_rt)
    smoothed[:, 3:6] = smooth(unwrapped[:, 3:6], sigma_rr)
    d["pose"] = smoothed.astype(pose.dtype)
    d["object_translation"] = smooth_depth_side(d["object_translation"], sigma_od, sigma_object)
    d["object_rotation"] = smooth_rotations(d["object_rotation"], sigma_object_rot)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sigma-human", type=float, default=4.0)
    ap.add_argument("--sigma-object", type=float, default=6.0)
    ap.add_argument("--sigma-object-rot", type=float, default=0.0)
    ap.add_argument("--sigma-root-translation", type=float, help="pose 0:3 (default: --sigma-human)")
    ap.add_argument("--sigma-root-rotation", type=float, help="pose 3:6 (default: --sigma-human)")
    ap.add_argument("--sigma-object-depth", type=float, help="object depth along the camera ray (default: --sigma-object)")
    args = ap.parse_args()
    sigma_rt = args.sigma_human if args.sigma_root_translation is None else args.sigma_root_translation
    sigma_rr = args.sigma_human if args.sigma_root_rotation is None else args.sigma_root_rotation
    sigma_od = args.sigma_object if args.sigma_object_depth is None else args.sigma_object_depth
    args.out.mkdir(parents=True, exist_ok=True)
    for f in sorted(args.src.glob("episode_*.npz")):
        d = dict(np.load(f, allow_pickle=True))
        pose, t0 = d["pose"], d["object_translation"]
        d = smooth_episode(d, args.sigma_human, sigma_rt, sigma_rr, args.sigma_object, sigma_od, args.sigma_object_rot)
        np.savez(args.out / f.name, **d)
        for extra in f.parent.glob(f.stem + "_*"):
            shutil.copy2(extra, args.out / extra.name)
        print(f"{f.stem}: T={len(pose)} obj accel {accel(t0):.4f} -> {accel(d['object_translation']):.4f}, "
              f"root accel {accel(pose[:, :3]):.4f} -> {accel(d['pose'][:, :3]):.4f}, "
              f"obj shift {np.linalg.norm(d['object_translation'] - t0, axis=1).mean():.4f}")


if __name__ == "__main__":
    main()
