"""Hold the object still while nobody touches it (CD-O / ACC-O; v2d_cari4d image, GPU).

An object no body part is near cannot move, but the tracker's estimate of it can (test paint roller: 8-25 cm while
lying on the table; white desk: 82 cm). Frames where every body vertex (hands only with --hands-only; a desk can be
pushed with a foot) is more than --gap from the object's surface, in stretches of at least --min-len frames, get one
pose: the median translation and the chordal mean rotation of the stretch. The ends of each stretch ramp from the
tracked pose to that one over --ramp frames, so contact frames keep their pose and nothing jumps.

14-episode validation (on h50_1h), CD-O 12.116 ->
    gap 0.15 (default) 12.092 (1 better, none worse; ACC-O 0.0555 same) | 0.10 12.074 (ACC-O 0.0577) |
    --hands-only 12.500 (ep 13 worse) | --translation-only 12.087
The validation tracks rarely drift while untouched; the test ones do (paint roller, white desk, black pan).

    python scripts/track1/object_static_untouched.py --pred <dir> --out <dir> --kit /k --mhr-model ...
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_hand_clearance import hand_vertices, wrists_of  # noqa: E402
from tier1_validation import TorchMHR, kit_modules  # noqa: E402


def stretches(free: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, a = [], None
    for i, f in enumerate(list(free) + [False]):
        if f and a is None:
            a = i
        if not f and a is not None:
            if i - a >= min_len:
                out.append((a, i))
            a = None
    return out


def chordal_mean(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(R.sum(0))
    m = u @ vt
    if np.linalg.det(m) < 0:
        u[:, -1] *= -1
        m = u @ vt
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--mhr-model", type=Path, required=True)
    ap.add_argument("--gap", type=float, default=0.15, help="metres; no body vertex this close = untouched")
    ap.add_argument("--min-len", type=int, default=15, help="frames; shorter untouched stretches are left alone")
    ap.add_argument("--ramp", type=int, default=8, help="frames blended at each end of a stretch")
    ap.add_argument("--hands-only", action="store_true")
    ap.add_argument("--translation-only", action="store_true", help="keep the tracked rotation")
    ap.add_argument("--ends-only", action="store_true",
                    help="only the stretches before the first and after the last contact (the object waits on its support)")
    args = ap.parse_args()

    ms, budget_mesh = kit_modules(args.kit)
    body = TorchMHR(args.mhr_model, device="cuda")
    sel = hand_vertices(body, set(wrists_of(body)))[::3] if args.hands_only else slice(None, None, 5)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for npz in sorted(args.pred.glob("episode_*.npz")):
        ep = int(npz.stem[8:])
        for extra in npz.parent.glob(npz.stem + "_*"):
            shutil.copy2(extra, args.out / extra.name)
        d = dict(np.load(npz, allow_pickle=True))
        T = len(d["pose"])
        V, _ = body(np.concatenate([d["pose"], np.broadcast_to(d["scales"], (T, 68))], 1), d["shape"])
        B = torch.as_tensor(np.asarray(V)[:, sel], dtype=torch.float32, device="cuda")
        mv, _ = budget_mesh(Path(str(npz).replace(".npz", "_object.glb")), 4096, 4096)
        loc = torch.as_tensor(np.asarray(mv, float)[::4], dtype=torch.float32, device="cuda")
        R = np.asarray(d["object_rotation"], float)
        t = np.asarray(d["object_translation"], float)
        s = float(np.asarray(d["object_scale"]).reshape(()))
        Rt, tt = torch.as_tensor(R, dtype=torch.float32, device="cuda"), torch.as_tensor(t, dtype=torch.float32, device="cuda")
        gap = np.array([torch.cdist(B[i], s * loc @ Rt[i].T + tt[i]).amin().item() for i in range(T)])
        R2, t2 = R.copy(), t.copy()
        segs = stretches(gap > args.gap, args.min_len)
        if args.ends_only:
            segs = [(a, b) for a, b in segs if a == 0 or b == T]
        for a, b in segs:
            tm, Rm = np.median(t[a:b], 0), chordal_mean(R[a:b])
            for i in range(a, b):
                w = min(1.0, (i - a + 1) / (args.ramp + 1) if a > 0 else 1.0, (b - i) / (args.ramp + 1) if b < T else 1.0)
                t2[i] = (1 - w) * t[i] + w * tm
                if not args.translation_only:
                    r = Rotation.from_matrix(np.stack([R[i], Rm]))
                    R2[i] = Slerp([0, 1], r)([w]).as_matrix()[0]
        d["object_translation"] = t2.astype(np.asarray(d["object_translation"]).dtype)
        d["object_rotation"] = R2.astype(np.asarray(d["object_rotation"]).dtype)
        np.savez(args.out / npz.name, **d)
        report[ep] = {"stretches": segs, "frames": int(sum(b - a for a, b in segs)),
                      "shift_cm_mean": float(np.linalg.norm(t2 - t, axis=1).mean() * 100)}
        print(f"episode {ep}: {len(segs)} stretches, {report[ep]['frames']}/{T} frames, shift {report[ep]['shift_cm_mean']:.1f} cm", flush=True)
    (args.out / "static_untouched.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "episodes": report}, indent=1))


if __name__ == "__main__":
    main()
