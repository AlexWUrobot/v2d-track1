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

A small object held in one hand can touch it on the wrong side (ours: the near face of the mug, truth: the handle),
so --held-size / --held-max-both instead put its centre at the depth of the hand vertices within 5 cm of it. On the
truth that gap is -2.5 to +2.6 cm for the mug, iron, bowl and bat, but -17 to +28 cm for big objects, and a
two-handed grip holds even a small box by its edges (snack box: 24.5 -> 37.2). 14-episode validation, from 13.18:
    held-size 0.35 13.24 | 0.50 12.88 (mug 20.9 -> 11.0, iron 15.4 -> 10.4, bowl 10.2 -> 8.3, snack box 24.5 -> 37.2)
    held-size 0.50, held-max-both 0.3: 12.12 (only the mug and the iron move; none worse)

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


def held_factor(H: torch.Tensor, P: torch.Tensor, target: float, near: float = 0.05) -> float:
    """lam that puts the object centre's ray depth `target` behind the hand vertices within `near` of its surface."""
    d = torch.cdist(H, P).amin(1)
    h = H[d < near]
    if len(h) < 5:
        return float("nan")
    c = P.mean(0)
    ray = c / c.norm()
    return float((h.mean(0) @ ray + target) / (c @ ray))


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
    ap.add_argument("--held-size", type=float, default=0.0,
                    help="metres; objects whose largest extent is below this get their centre's depth matched to the "
                         "holding hand's (+ --held-target) instead of the contact rule; 0 = off")
    ap.add_argument("--held-target", type=float, default=0.0, help="metres the centre sits behind the hand")
    ap.add_argument("--held-max-both", type=float, default=1.0,
                    help="held rule only when both hands are within 5 cm of the object in at most this fraction of the "
                         "contact frames (a two-handed grip holds an object by its edges, not around its centre)")
    ap.add_argument("--contact-body", choices=["hands", "all", "fallback"], default="hands",
                    help="vertices the contact rule may touch: the hands, the whole body (a foot pushes a desk, a box rests "
                         "on the torso), or the hands first and the whole body when the hands give too few contact frames")
    ap.add_argument("--budget", type=int, nargs=2, default=(4096, 4096))
    args = ap.parse_args()

    ms, budget_mesh = kit_modules(args.kit)
    dev = "cuda"
    body = TorchMHR(args.mhr_model, device=dev)
    hands = hand_vertices(body, set(wrists_of(body)))[::3]
    per_hand = [np.isin(hands, hand_vertices(body, {w})) for w in wrists_of(body)]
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
        Bs = torch.as_tensor(verts[:, np.union1d(np.arange(0, verts.shape[1], 8), hands)], dtype=torch.float32, device=dev)
        R = torch.as_tensor(np.asarray(d["object_rotation"], float), dtype=torch.float32, device=dev)
        t = np.asarray(d["object_translation"], float)
        tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
        s = float(np.asarray(d["object_scale"]).reshape(()))
        size = float((s * (local.amax(0) - local.amin(0))).max())
        both = 0.0
        if size < args.held_size:
            near = np.array([[torch.cdist(Hs[i][m], s * local @ R[i].T + tt[i]).amin().item() < 0.05 for m in per_hand]
                             for i in range(0, T, 2)])
            both = float(near.all(1)[near.any(1)].mean()) if near.any() else 0.0
        lam = np.full(T, np.nan)
        if size < args.held_size and both <= args.held_max_both:
            lam = np.array([held_factor(Hs[i], s * local @ R[i].T + tt[i], args.held_target) for i in range(T)])
            lam = np.clip(lam, 1 - args.max_change, 1 + args.max_change)
        if np.isfinite(lam).sum() < max(10, 0.2 * T):   # not held (often enough): the contact rule
            C = Bs if args.contact_body == "all" else Hs
            lam = np.array([contact_factor(C[i], s * local @ R[i].T + tt[i], tt[i], lams, args.touch) for i in range(T)])
            if args.contact_body == "fallback" and np.isfinite(lam).sum() < max(10, 0.2 * T):
                lam = np.array([contact_factor(Bs[i], s * local @ R[i].T + tt[i], tt[i], lams, args.touch) for i in range(T)])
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
        report[ep] = {"size": size, "both_hands": both, "contact_frames": float(valid.mean()), "touching_already": float(np.mean(lam[valid] == 1)) if valid.any() else 0.0,
                      "factor_median": float(np.median(corr)), "shift_cm_mean": float(np.mean(np.abs(corr - 1) * np.linalg.norm(t, axis=1)) * 100)}
        print(f"episode {ep}: " + "  ".join(f"{k} {v:.3f}" for k, v in report[ep].items()), flush=True)
    (args.out / "contact_depth.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "episodes": report}, indent=1))


if __name__ == "__main__":
    main()
