"""Slide each Track 1 object along its camera ray until it touches a hand (CD-O; v2d_cari4d image, GPU).

On the 14-episode validation the object-centre error is mostly depth along the camera ray, and mostly one offset per
episode (10.7 cm mean |offset|, 7.1 cm varying, 5.6 cm sideways): a monocular mesh a few percent too big sits the
same few percent too far. In the truth the object touches a hand in 90-98% of the scored frames; ours often floats
2-4 cm off it (episodes 1 and 3: touching in 42% and 52% of frames). The hands are better placed in depth (6.4 cm), so
per frame: the depth factor lam (object translation x lam, which keeps the object where it is in the image) closest to
1 at which the object's surface comes within --touch of a hand vertex; frames already touching keep lam = 1, frames
with no contact within --max-change are skipped. Then either one factor per episode (median, --sigma 0) or the per-frame
factor smoothed in time.

14-episode validation (on v11 + floor), CD-O 13.95 ->
    per episode, touch 1 cm 13.61 | 2 cm 13.18 (default; only episode 8 moves: 15.1 -> 4.3, none worse) | 3 cm 13.29
    per episode, median over the frames that need a change only: 15.28 (worse)
    per frame, smoothed sigma 5 / 15 / 40: 15.04 / 14.89 / 14.73 (worse: the error is an offset, not a drift)
Kaggle CD-O (v22): 21.617 -> 21.016 (touch 1 cm) -> 20.970 (touch 2 cm); episodes 18 and 19 move.

    python scripts/track1/object_contact_depth.py --pred <dir> --out <dir> --kit /k --mhr-model ... [--sigma 0]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_hand_clearance import hand_vertices, wrists_of  # noqa: E402
from tier1_validation import TorchMHR, kit_modules  # noqa: E402


def contact_factor(H: torch.Tensor, P: torch.Tensor, t: torch.Tensor, lams: torch.Tensor, touch: float) -> float:
    """lam closest to 1 at which min |hand - (object points + (lam - 1) t)| < touch; nan if none."""
    gaps = []
    for a in range(0, len(lams), 16):
        shift = (lams[a:a + 16, None] - 1) * t[None]                                  # (k, 3)
        d = torch.cdist(H[None] - shift[:, None], P[None].expand(len(shift), -1, -1))  # (k, n, m)
        gaps.append(d.amin((1, 2)))
    ok = torch.cat(gaps) < touch
    if not ok.any():
        return float("nan")
    cand = lams[ok]
    return float(cand[(cand - 1).abs().argmin()])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--mhr-model", type=Path, required=True)
    ap.add_argument("--sigma", type=float, default=0.0, help="frames; 0 = one factor per episode (median)")
    ap.add_argument("--touch", type=float, default=0.02, help="metres; surface within this of a hand vertex is contact")
    ap.add_argument("--max-change", type=float, default=0.15, help="largest |lam - 1| searched")
    ap.add_argument("--moving-only", action="store_true",
                    help="per-episode factor: median over the frames that need a change (not those already touching)")
    ap.add_argument("--strength", type=float, default=1.0, help="apply this fraction of the correction")
    ap.add_argument("--budget", type=int, nargs=2, default=(4096, 4096))
    args = ap.parse_args()

    ms, budget_mesh = kit_modules(args.kit)
    dev = "cuda"
    body = TorchMHR(args.mhr_model, device=dev)
    hands = hand_vertices(body, set(wrists_of(body)))[::3]
    lams = torch.arange(1 - args.max_change, 1 + args.max_change + 1e-9, 0.005, device=dev)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for npz in sorted(args.pred.glob("episode_*.npz")):
        ep = int(npz.stem[8:])
        for extra in npz.parent.glob(npz.stem + "_*"):
            shutil.copy2(extra, args.out / extra.name)
        d = dict(np.load(npz, allow_pickle=True))
        mesh_v, _ = budget_mesh(Path(str(npz).replace(".npz", "_object.glb")), *args.budget)
        local = torch.as_tensor(np.asarray(mesh_v, float)[::2], dtype=torch.float32, device=dev)
        T = len(d["pose"])
        verts, _ = body(np.concatenate([d["pose"], np.broadcast_to(d["scales"], (T, 68))], 1), d["shape"])
        Hs = torch.as_tensor(verts[:, hands], dtype=torch.float32, device=dev)
        R = torch.as_tensor(np.asarray(d["object_rotation"], float), dtype=torch.float32, device=dev)
        t = np.asarray(d["object_translation"], float)
        tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
        s = float(np.asarray(d["object_scale"]).reshape(()))
        lam = np.array([contact_factor(Hs[i], s * local @ R[i].T + tt[i], tt[i], lams, args.touch) for i in range(T)])
        valid = np.isfinite(lam)
        if valid.sum() < max(10, 0.2 * T):
            corr = np.ones(T)
        elif args.sigma <= 0:
            moving = lam[valid & (lam != 1)]
            corr = np.full(T, np.median(moving) if args.moving_only and moving.size else np.median(lam[valid]))
        else:
            filled = np.interp(np.arange(T), np.flatnonzero(valid), lam[valid])
            corr = gaussian_filter1d(filled, args.sigma, mode="nearest")
        corr = 1 + args.strength * (corr - 1)
        d["object_translation"] = (t * corr[:, None]).astype(np.asarray(d["object_translation"]).dtype)
        np.savez(args.out / npz.name, **d)
        report[ep] = {"contact_frames": float(valid.mean()), "touching_already": float(np.mean(lam[valid] == 1)) if valid.any() else 0.0,
                      "factor_median": float(np.median(corr)), "shift_cm_mean": float(np.mean(np.abs(corr - 1) * np.linalg.norm(t, axis=1)) * 100)}
        print(f"episode {ep}: " + "  ".join(f"{k} {v:.3f}" for k, v in report[ep].items()), flush=True)
    (args.out / "contact_depth.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "episodes": report}, indent=1))


if __name__ == "__main__":
    main()
