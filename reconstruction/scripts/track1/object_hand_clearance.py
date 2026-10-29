"""Push each Track 1 object just clear of the hands in every frame it intersects them (v2d_cari4d image, GPU).

PEN scores how deep the hand vertices sit inside the object mesh (winding number > 0.5 means inside), after the
mesh goes through the kit's face/vertex budget. Kaggle's hand vertex set is not public, so this clears every
vertex skinned to a hand (not the validation's 256-per-hand subset) by --margin. Per frame, while any hand vertex
is inside, the object takes the smallest translation that clears every hand vertex (searched over SHIFTS_M along the
direction away from the penetrating vertices and 26 grid directions; following the closest surface fails on SAM3D
meshes, which are not watertight). Rotation and scale are untouched. Shifts are made per frame without smoothing,
so this variant is meant for the PEN board only.

    python scripts/track1/object_hand_clearance.py --pred data/track1/submission_episodes_v8_camscale \
        --out data/track1/submission_episodes_v10_clear --kit /k --mhr-model data/weights/mhr_official/mhr_model.pt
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
from tier1_validation import TorchMHR, kit_modules  # noqa: E402

SHIFTS_M = (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3)
GRID_DIRS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
GRID_DIRS /= np.linalg.norm(GRID_DIRS, axis=1, keepdims=True)


def winding_inside(points: torch.Tensor, tri: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Generalised winding number > 0.5 per point (the kit's inside test), points (P,3), tri (F,3,3)."""
    out = []
    for s in range(0, len(points), chunk):
        a, b, c = (tri[None, :, k] - points[s:s + chunk, None] for k in range(3))
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out.append(torch.atan2(num, den).sum(-1).abs() / (2 * np.pi) > 0.5)
    return torch.cat(out)


def inside_points(local: np.ndarray, lo: np.ndarray, hi: np.ndarray, tri: torch.Tensor, dev: str) -> np.ndarray:
    """Indices of the object-local points inside the mesh."""
    near = np.flatnonzero(((local >= lo) & (local <= hi)).all(1))
    if near.size == 0:
        return near
    return near[winding_inside(torch.as_tensor(local[near], dtype=tri.dtype, device=dev), tri).cpu().numpy()]


def clearing_shift(hands, t, R, s, inside, dirs, inside_of, margin):
    """The smallest camera-frame translation (over SHIFTS_M x dirs) that leaves no hand vertex inside, plus margin.
    Candidates are screened on the vertices that were inside, then confirmed on all of them."""
    for m in SHIFTS_M:
        for d in dirs:
            if inside_of((hands[inside] - t - m * d) @ R / s).size:
                continue
            step = (m + margin) * d
            if inside_of((hands - t - step) @ R / s).size == 0:
                return step
    return None


def hand_vertices(body: TorchMHR, wrists: set[int]) -> np.ndarray:
    """Every vertex whose dominant skinning joint is a wrist or lies under one."""
    skin = body.model.character_torch.linear_blend_skinning
    idx = skin.skin_indices_flattened.cpu().numpy().astype(np.int64)
    w = skin.skin_weights_flattened.cpu().numpy()
    vert = body._skin_vertex_ids(len(idx))
    dominant, best = np.zeros(18439, np.int64), np.zeros(18439)
    for v, j, wt in zip(vert, idx, w):
        if wt > best[v]:
            best[v], dominant[v] = wt, j
    parents = body.model.character_torch.skeleton.joint_parents.cpu().numpy().astype(np.int64)
    hand_joints = set()
    for j in range(len(parents)):
        k = j
        while k >= 0:
            if k in wrists:
                hand_joints.add(j)
                break
            k = parents[k]
    return np.flatnonzero(np.isin(dominant, sorted(hand_joints)))


def wrists_of(body: TorchMHR) -> list[int]:
    parents = body.model.character_torch.skeleton.joint_parents.cpu().numpy().astype(np.int64)
    children = [[] for _ in parents]
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)

    def size(j):
        return 1 + sum(size(c) for c in children[j])

    sizes = [size(j) for j in range(len(parents))]
    return [j for j in range(len(parents)) if 12 <= sizes[j] <= 30 and all(sizes[c] <= 6 for c in children[j])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True, help="folder of Track 1 episode NPZs + _object meshes")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kit", type=Path, required=True, help="v2d_submission_kit (for the mesh budget)")
    ap.add_argument("--mhr-model", type=Path, required=True)
    ap.add_argument("--margin", type=float, default=0.002, help="clearance past the surface, metres")
    ap.add_argument("--budget", type=int, nargs=2, default=(4096, 4096), help="faces, vertices")
    ap.add_argument("--frames", type=Path, help="JSON {episode: [scored frames]}; only these frames are cleared")
    ap.add_argument("--episodes", type=int, nargs="*")
    args = ap.parse_args()
    scored = {int(e): f for e, f in json.loads(args.frames.read_text()).items()} if args.frames else {}

    ms, budget_mesh = kit_modules(args.kit)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    body = TorchMHR(args.mhr_model, device=dev)
    hands = hand_vertices(body, set(wrists_of(body)))
    print(f"{len(hands)} hand vertices", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for npz in sorted(args.pred.glob("episode_*.npz")):
        ep = int(npz.stem[8:])
        glb = Path(str(npz).replace(".npz", "_object.glb"))
        if args.episodes and ep not in args.episodes:
            continue
        d = dict(np.load(npz))
        mesh_v, mesh_f = budget_mesh(glb, *args.budget)
        mesh_f = ms._mesh_faces(np.asarray(mesh_f, float), len(mesh_v))
        keep = np.linalg.norm(np.cross(mesh_v[mesh_f[:, 1]] - mesh_v[mesh_f[:, 0]],
                                       mesh_v[mesh_f[:, 2]] - mesh_v[mesh_f[:, 0]]), axis=1) > 0
        mesh_f = mesh_f[keep]
        tri = torch.as_tensor(mesh_v[mesh_f], dtype=torch.float32, device=dev)
        lo, hi = mesh_v.min(0), mesh_v.max(0)

        T = len(d["pose"])
        params = np.concatenate([d["pose"], np.broadcast_to(d["scales"], (T, 68))], 1)
        verts, _ = body(params, d["shape"])
        H = verts[:, hands]
        R, t, s = np.asarray(d["object_rotation"], float), np.asarray(d["object_translation"], float).copy(), \
            float(np.asarray(d["object_scale"]).reshape(()))
        frames_hit, unresolved, shift = 0, 0, np.zeros(T)
        for i in scored.get(ep, range(T)):
            inside_of = lambda local: inside_points(local, lo, hi, tri, dev)
            local = (H[i] - t[i]) @ R[i] / s                          # the kit's object-local hand points
            inside = inside_of(local)
            if inside.size == 0:
                continue
            frames_hit += 1
            away = t[i] - H[i][inside].mean(0)
            dirs = np.concatenate([away[None] / max(np.linalg.norm(away), 1e-9), GRID_DIRS])
            step = clearing_shift(H[i], t[i], R[i], s, inside, dirs, inside_of, args.margin)
            if step is None:
                unresolved += 1
                continue
            t[i] += step
            shift[i] = np.linalg.norm(step)
        d["object_translation"] = t.astype(np.asarray(d["object_translation"]).dtype)
        np.savez(args.out / npz.name, **d)
        shutil.copyfile(glb, args.out / glb.name)
        report[ep] = {"frames_moved": int(frames_hit), "unresolved": int(unresolved), "frames": T, "mean_shift_cm_moved": float(shift[shift > 0].mean() * 100) if frames_hit else 0.0,
                      "max_shift_cm": float(shift.max() * 100)}
        print(f"episode {ep}: moved {frames_hit}/{T} frames ({unresolved} unresolved), mean shift {report[ep]['mean_shift_cm_moved']:.2f} cm,"
              f" max {report[ep]['max_shift_cm']:.2f} cm", flush=True)
    (args.out / "hand_clearance.json").write_text(json.dumps({"margin": args.margin, "episodes": report}, indent=1))


if __name__ == "__main__":
    main()
