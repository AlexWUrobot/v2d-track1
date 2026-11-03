"""Review video for Track 1 test episodes: the submitted body and object drawn over the input video, next to a top view.

Left: input frame with the SAM2 person (green) / object (yellow) mask outlines that the pipeline tracked, our body's
vertices (blue) and object surface (red) projected with the run's intrinsics. Right: top view (depth to the right, 50 cm
ticks) so depth errors that the image hides are visible. No ground truth exists for the test videos.
    python scripts/track1/experiments/render_test_overlay.py --pred data/track1/submission_episodes_v33_snap_held \
        --work data/track1 --kit /k --mhr-model data/weights/mhr_official/mhr_model.pt --episodes 0 3 --out-dir <dir>
"""
import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tier1_validation import TorchMHR, kit_modules  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("pred", "work", "kit", "mhr_model", "out_dir"):
    ap.add_argument("--" + k.replace("_", "-"), type=Path, required=True)
ap.add_argument("--episodes", type=int, nargs="+", required=True)
ap.add_argument("--height", type=int, default=540)
a = ap.parse_args()
ms, budget_mesh = kit_modules(a.kit)
body = TorchMHR(a.mhr_model)
a.out_dir.mkdir(parents=True, exist_ok=True)
H = a.height


def outline(img, mask, colour, scale):
    m = cv2.resize((mask > 0).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, colour, 2)


for ep in a.episodes:
    seq = f"episode_{ep:06d}"
    W = a.work / f"ep{ep:03d}"
    d = np.load(a.pred / f"{seq}.npz", allow_pickle=True)
    T = len(d["pose"])
    V, _ = body(np.concatenate([d["pose"], np.broadcast_to(d["scales"], (T, 68))], 1), d["shape"])
    V = np.asarray(V)[:, ::7]
    mv, _ = budget_mesh(a.pred / f"{seq}_object.glb", 4096, 4096)
    loc = np.asarray(mv, float)
    s = float(np.asarray(d["object_scale"]).reshape(()))
    O = s * np.einsum("kj,tij->tki", loc, np.asarray(d["object_rotation"], float)) + np.asarray(d["object_translation"], float)[:, None]
    ref = torch.load(W / f"cari4d/{seq}/inference/refined.pth", map_location="cpu", weights_only=False)
    K = np.asarray(ref["observations"]["K_full"], float)
    masks = h5py.File(W / f"{seq}_masks_k0.h5", "r")[seq]
    allp = np.concatenate([V[::5].reshape(-1, 3), O[::5].reshape(-1, 3)])
    lo, hi = np.percentile(allp, 1, 0), np.percentile(allp, 99, 0)
    span = max(hi[2] - lo[2], hi[0] - lo[0]) * 1.15
    cz, cx = (hi[2] + lo[2]) / 2, (hi[0] + lo[0]) / 2
    cap = cv2.VideoCapture(str(W / f"{seq}.0.color.mp4"))
    out = None
    for i in range(T):
        ok, im = cap.read()
        if not ok:
            break
        if i % 2:
            continue
        sc = H / im.shape[0]
        im = cv2.resize(im, (int(im.shape[1] * sc), H))
        for name, col in (("person_mask", (60, 200, 60)), ("obj_rend_mask", (0, 220, 255))):
            key = f"{i:06d}-k0.{name}.png"
            if key in masks:
                outline(im, masks[key][()], col, sc)
        top = np.full((H, H, 3), 255, np.uint8)
        for P, col in ((V[i], (220, 120, 40)), (O[i], (40, 40, 230))):
            z = np.clip(P[:, 2], 1e-3, None)
            u, v = (K[i, 0, 0] * P[:, 0] / z + K[i, 0, 2]) * sc, (K[i, 1, 1] * P[:, 1] / z + K[i, 1, 2]) * sc
            m = (u >= 0) & (u < im.shape[1] - 1) & (v >= 0) & (v < H - 1)
            im[v[m].astype(int), u[m].astype(int)] = col
            px, py = ((P[:, 2] - cz) / span + 0.5) * H, (-(P[:, 0] - cx) / span + 0.5) * H
            m = (px >= 0) & (px < H) & (py >= 0) & (py < H)
            top[py[m].astype(int), px[m].astype(int)] = col
        for zz in np.arange(np.ceil((cz - span / 2) * 2) / 2, cz + span / 2, 0.5):
            x = int(((zz - cz) / span + 0.5) * H)
            cv2.line(top, (x, 0), (x, 10), (0, 0, 0), 1)
            cv2.putText(top, f"{zz:.1f}m", (x + 2, 22), 0, 0.4, (0, 0, 0), 1)
        cv2.putText(im, f"test ep {ep}  frame {i}  object depth {np.linalg.norm(O[i].mean(0)):.2f} m", (8, 24), 0, 0.6, (0, 255, 255), 2)
        cv2.putText(top, "top view (depth ->)  blue body  red object", (8, H - 10), 0, 0.45, (0, 0, 0), 1)
        row = np.concatenate([im, top], 1)
        if out is None:
            out = cv2.VideoWriter(str(a.out_dir / f"test_ep{ep:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (row.shape[1], row.shape[0]))
        out.write(row)
    out.release()
    print("wrote", a.out_dir / f"test_ep{ep:03d}.mp4", flush=True)
