"""Floor constraint: keep the person's lowest foot point on one floor plane per episode (CD-H).

From gsadhas/CARI4D-v2d challenge/floor_constrain.py (commit 758f238), adapted to this repo's paths. The scorer aligns
each episode once, on the first scored frame's human, so a slow drift of the body's depth after that frame is CD-H
error. Fit one plane through the predicted lowest foot points of all frames (RANSAC), slide each frame's body along
the camera ray through its foot point onto the plane, and smooth that correction in time.

The original smooths with sigma 5 frames; on the 14-episode validation (ACC recipe, v11) that also follows foot
contact noise (CD-H better on 8 episodes, worse on 6, half the gain from episode 12). Sigma 30 keeps only the trend:
    v11                       CD-H 8.26  CD-O 14.38  ACC-H 0.1365  ACC-O 0.0555  PEN 0.0175
    + floor, sigma 5          CD-H 7.67  CD-O 13.99  ACC-H 0.1369  ACC-O 0.0555  PEN 0.0142
    + floor, sigma 30         CD-H 7.46  CD-O 13.95  ACC-H 0.1365  ACC-O 0.0555  PEN 0.0146   (7.31 -> 7.09 w/o ep 12)
    + floor, sigma 30, object moved with the body (--move-object): ACC-O worse (0.0606 at sigma 5)
    --planted 0.003 / 0.006 / 0.012 (only frames with a still foot): CD-H 7.48 / 7.49 / 7.44 (no gain)
    --planes with the TRUE floor plane (oracle): CD-H 8.93 (sigma 30), worse: our lowest foot point is not where the
    truth's is relative to the body, so even a perfect plane doesn't give the depth. The floor step is saturated.

    python scripts/track1/floor_constrain.py --src data/track1/submission_episodes_v22_cdh \
        --out data/track1/submission_episodes_v23_cdh --kit /k --mhr-model data/weights/mhr_official/mhr_model.pt
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d


def fit_plane(points: np.ndarray, iters: int = 200, tol: float = 0.03, seed: int = 0) -> tuple[np.ndarray, float, float]:
    """RANSAC plane (n, d) with n.p + d = 0, refined by least squares on the inliers; also the inlier fraction."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(points @ n - n @ a) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    q = points[best]
    centre = q.mean(0)
    n = np.linalg.svd(q - centre)[2][-1]
    return n, -n @ centre, best.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, required=True, help="v2d_submission_kit (for tools/track1/mesh_to_mhr_params.py)")
    ap.add_argument("--mhr-model", required=True)
    ap.add_argument("--sigma", type=float, default=30.0, help="frames, smoothing of the per-frame depth correction")
    ap.add_argument("--foot-quantile", type=float, default=0.02, help="lowest fraction of vertices taken as the foot point")
    ap.add_argument("--move-object", action="store_true", help="shift the object by the same offset")
    ap.add_argument("--planted", type=float, default=0.0,
                    help="m/frame; > 0: correct only from frames whose foot point moves less than this (a planted foot "
                         "is on the floor; a lifted or sliding one is not) and interpolate between them")
    ap.add_argument("--planes", type=Path, default=None, help="JSON {episode: [nx, ny, nz, d]}: use these planes (oracle tests)")
    args = ap.parse_args()
    planes = json.loads(args.planes.read_text()) if args.planes else {}
    sys.path.insert(0, str(args.kit / "tools/track1"))
    from mesh_to_mhr_params import MHR

    args.out.mkdir(parents=True, exist_ok=True)
    mhr = MHR(args.mhr_model, "cuda", chunk=128, precision="float32")
    for f in sorted(args.src.glob("episode_*.npz")):
        for extra in args.src.glob(f.stem + "_*"):
            shutil.copy2(extra, args.out / extra.name)
        d = dict(np.load(f, allow_pickle=True))
        pose = torch.tensor(d["pose"]).double().cuda()
        z = torch.tensor(np.concatenate([d["scales"], d["shape"]]))[None].double().cuda()
        verts = mhr.run(pose, z)[0].cpu().numpy() / 1000.0  # [T, V, 3] m, camera frame
        T = len(verts)
        # "down" = from the head to the feet, over the episode
        down = np.median(verts[:, verts[0, :, 1].argmax()] - verts[:, verts[0, :, 1].argmin()], axis=0)
        down /= np.linalg.norm(down)
        k = max(1, int(args.foot_quantile * verts.shape[1]))
        idx = np.argsort(-(verts @ down), axis=1)[:, :k]
        foot = np.take_along_axis(verts, idx[..., None], axis=1).mean(1)  # [T, 3] lowest foot point
        n, dd, inlier = fit_plane(foot)
        if str(int(f.stem[8:])) in planes:
            *n, dd = planes[str(int(f.stem[8:]))]
            n = np.asarray(n)
        lam = -dd / (foot @ n)  # scale along the ray to hit the plane
        lam = np.where(np.isfinite(lam) & (lam > 0.5) & (lam < 2.0), lam, 1.0)
        planted = np.ones(T, bool)
        if args.planted > 0:
            speed = np.linalg.norm(np.gradient(foot, axis=0), axis=1)
            planted = speed < args.planted
            if planted.sum() >= max(10, 0.1 * T):
                lam = np.interp(np.arange(T), np.flatnonzero(planted), lam[planted])
        shift = gaussian_filter1d((lam - 1.0)[:, None] * foot, args.sigma, axis=0, mode="nearest")  # [T, 3] m
        # root translation: the parameter change that moves the body by one metre along each axis
        J = []
        for ax in range(3):
            dp = torch.zeros_like(pose[:1])
            dp[0, ax] = 1.0
            J.append((mhr.run(pose[:1] + dp, z)[0] - mhr.run(pose[:1], z)[0]).mean(1)[0].cpu().numpy() / 1000.0)
        J = np.stack(J, 1)  # metres per unit of pose[0:3]
        d["pose"] = d["pose"].copy()
        d["pose"][:, :3] += (shift @ np.linalg.inv(J).T).astype(d["pose"].dtype)
        if args.move_object:
            d["object_translation"] = (d["object_translation"] + shift).astype(d["object_translation"].dtype)
        np.savez(args.out / f.name, **d)
        print(f"{f.stem}: floor inliers {inlier:.0%}, planted {planted.mean():.0%}, shift mean {100 * np.linalg.norm(shift, axis=1).mean():.1f} cm", flush=True)


if __name__ == "__main__":
    main()
