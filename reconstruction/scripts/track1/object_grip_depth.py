"""Object depth from the rigid grip: a held object moves and turns with the hand that holds it (CD-O; v2d_cari4d, GPU).

While a hand grips an object, the grip point is fixed on the object, so the lever arm from the hand to the object's
origin is constant in the object frame: R(t)^T (lam * t(t) - p(t)) = r0, with t the object translation, R its
rotation and p the holding hand's centre. Sliding the object along its camera ray (t -> lam t) keeps its image but
scales its motion; only one lam makes the object move rigidly with the hand. The equations are linear in lam and one
r0 per hand, so a least-squares fit over the held frames gives lam (and the lever arm). It needs motion: episodes whose
holding hand travels less than --min-travel, or with fewer than --min-frames held frames, are copied unchanged.

    python scripts/track1/object_grip_depth.py --pred <dir> --out <dir> --kit /k --mhr-model ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_hand_clearance import hand_vertices, wrists_of  # noqa: E402
from tier1_validation import TorchMHR, kit_modules  # noqa: E402


def grip_fit(t: np.ndarray, R: np.ndarray, p: np.ndarray, who: np.ndarray) -> tuple[float, float]:
    """Least squares for lam and one lever arm per hand in R_i^T (lam t_i - p_i) = r0[who_i]; (lam, rms residual m)."""
    hands = sorted(set(who.tolist()))
    n = len(t)
    A = np.zeros((3 * n, 1 + 3 * len(hands)))
    b = np.zeros(3 * n)
    for i in range(n):
        Rt = R[i].T
        A[3 * i:3 * i + 3, 0] = Rt @ t[i]
        k = hands.index(who[i])
        A[3 * i:3 * i + 3, 1 + 3 * k:4 + 3 * k] = -np.eye(3)
        b[3 * i:3 * i + 3] = Rt @ p[i]
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = A @ x - b
    return float(x[0]), float(np.sqrt(np.mean(res.reshape(-1, 3) ** 2) * 3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--mhr-model", type=Path, required=True)
    ap.add_argument("--near", type=float, default=0.03, help="metres; a hand this close to the surface holds the object")
    ap.add_argument("--min-frames", type=int, default=30)
    ap.add_argument("--min-travel", type=float, default=0.15, help="metres; spread of the holding hand's path")
    ap.add_argument("--max-change", type=float, default=0.15)
    ap.add_argument("--max-residual", type=float, default=1.0, help="metres; skip fits whose rms residual is larger")
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    ms, budget_mesh = kit_modules(args.kit)
    body = TorchMHR(args.mhr_model, device="cuda")
    per_hand = [hand_vertices(body, {w})[::3] for w in wrists_of(body)]
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for npz in sorted(args.pred.glob("episode_*.npz")):
        ep = int(npz.stem[8:])
        for extra in npz.parent.glob(npz.stem + "_*"):
            shutil.copy2(extra, args.out / extra.name)
        d = dict(np.load(npz, allow_pickle=True))
        T = len(d["pose"])
        V, _ = body(np.concatenate([d["pose"], np.broadcast_to(d["scales"], (T, 68))], 1), d["shape"])
        V = np.asarray(V)
        mv, _ = budget_mesh(Path(str(npz).replace(".npz", "_object.glb")), 4096, 4096)
        loc = torch.as_tensor(np.asarray(mv, float)[::4], dtype=torch.float32, device="cuda")
        R = np.asarray(d["object_rotation"], float)
        t = np.asarray(d["object_translation"], float)
        s = float(np.asarray(d["object_scale"]).reshape(()))
        Rt, tt = torch.as_tensor(R, dtype=torch.float32, device="cuda"), torch.as_tensor(t, dtype=torch.float32, device="cuda")
        gaps = np.zeros((T, len(per_hand)))
        for k, hv in enumerate(per_hand):
            Hk = torch.as_tensor(V[:, hv], dtype=torch.float32, device="cuda")
            gaps[:, k] = [torch.cdist(Hk[i], s * loc @ Rt[i].T + tt[i]).amin().item() for i in range(T)]
        who = gaps.argmin(1)
        held = gaps.min(1) < args.near
        centres = np.stack([V[:, hv].mean(1) for hv in per_hand], 1)          # (T, hands, 3)
        p = centres[np.arange(T), who]
        rep = {"held_frames": int(held.sum())}
        lam = 1.0
        if held.sum() >= args.min_frames:
            travel = float(np.linalg.norm(p[held] - p[held].mean(0), axis=1).max())
            fit, res = grip_fit(t[held], R[held], p[held], who[held])
            rep.update(travel_m=travel, fit=fit, residual_m=res)
            if travel >= args.min_travel and res <= args.max_residual:
                lam = float(np.clip(fit, 1 - args.max_change, 1 + args.max_change))
        lam = 1 + args.strength * (lam - 1)
        rep["factor"] = lam
        d["object_translation"] = (t * lam).astype(np.asarray(d["object_translation"]).dtype)
        np.savez(args.out / npz.name, **d)
        report[ep] = rep
        print(f"episode {ep}: " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in rep.items()), flush=True)
    (args.out / "grip_depth.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "episodes": report}, indent=1))


if __name__ == "__main__":
    main()
