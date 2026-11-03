"""Local Track 1 validation on Track 2 Tier 1 episodes, whose multi-view capture gives ground truth.

Kaggle scores Track 1 against held-out references, at 5 uploads a day per metric. Tier 1 releases, for
30 other episodes of the same capture system, a third-person video plus the true body (SOMA-X) and the
true object pose and mesh. This turns that into a Track 1 validation set scored with the kit's own code:

    export   (kit venv: needs pyarrow)  Tier 1 parquets -> <work>/raw/episode_NNNNNN.npz
    dataset  (any python)               a Track 1-layout copy of the chosen episodes for run_track1_batch.py
    gt       (v2d_cari4d image, GPU)    SOMA-X body -> MHR lod1 vertices -> MHR parameters (the kit's
                                        mesh_to_mhr_params.py), plus the true object: <work>/gt/
    score    (v2d_cari4d image)         a prediction folder (Track 1 episode NPZs + meshes) against <work>/gt

    python scripts/track1/tier1_validation.py export --tier <tier_1_multiview_caption> --work data/t1val --episodes 0 5 7
    python scripts/track1/tier1_validation.py dataset --tier <tier_1_multiview_caption> --work data/t1val --episodes 0 5 7
    python scripts/track1/run_track1_batch.py detect --dataset data/t1val/dataset --work data/t1val/run
    python scripts/track1/run_track1_batch.py run --dataset data/t1val/dataset --work data/t1val/run
    # inside v2d_cari4d (repo mounted at /r, kit at /k):
    python scripts/track1/tier1_validation.py gt --work data/t1val --kit /k --soma-assets <soma assets> --mhr-model data/weights/mhr_official/mhr_model.pt
    python scripts/track1/tier1_validation.py score --work data/t1val --kit /k --pred data/t1val/run/submission_episodes --mhr-model ...

Body. Tier 1 bodies are SOMA-X with MHR identity. SOMA's mesh (18,056 vertices) is not MHR's (18,439), so each
MHR vertex is taken as a fixed barycentric mix of one SOMA triangle, read from the rest-pose wrap the SOMA assets
ship (MHR/SOMA_wrap_lod1.obj over MHR/base_body_lod1.obj: 0.6 mm mean in rest pose). The SOMA world is
diag(1,-1,-1) of the OpenCV world the object poses use (checked: the bowl sits 0.1 cm from the hand).

Scoring. The kit's episode_metrics / episode_penetration run unchanged. Kaggle's MHR asset (with its vertex
roles) is not public, so the body here is the public TorchScript model and the roles are approximations:
alignment = every 4th non-hand vertex, body surface = every 4th vertex, hands = 256 vertices per hand driven by
the wrist subtree. Scored frames follow the kit's rule: object visible, inside the hand-object contact span.
Absolute numbers will differ somewhat from Kaggle's; variants scored here are compared like with like.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

F = np.diag([1.0, -1.0, -1.0])
CONTACT_M = 0.02          # a hand vertex within 2 cm of the object surface is in contact
HAND_POINTS = 256         # per hand, as the kit's scene carries 512 hand points


def episode_list(tier: Path, episodes: list[int] | None) -> list[dict]:
    meta = [json.loads(line) for line in (tier / "meta/episodes_metadata.jsonl").open()]
    return [m for m in meta if episodes is None or m["episode_index"] in episodes]


# --- export / dataset (host side) -------------------------------------------------------------


def cmd_export(a) -> None:
    import pandas as pd
    out = a.work / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for m in episode_list(a.tier, a.episodes):
        ep = m["episode_index"]
        df = pd.read_parquet(a.tier / f"data/chunk-000/episode_{ep:06d}.parquet")
        arrays = {c.replace("observation.", "").replace(".", "_"): np.stack(df[c].to_numpy()) if df[c].dtype == object
                  else df[c].to_numpy() for c in df.columns if c.startswith("observation.")}
        np.savez(out / f"episode_{ep:06d}.npz", **arrays)
        shutil.copyfile(a.tier / m["mesh"], out / f"episode_{ep:06d}_object.glb")
        print(f"episode {ep}: {len(df)} frames, {m['object']}")
    shutil.copyfile(a.tier / "meta/episodes_metadata.jsonl", out / "episodes_metadata.jsonl")


def cmd_dataset(a) -> None:
    """Track 1 layout (what run_track1_batch.load_episodes reads); videos copied, as containers mount by path."""
    root = a.work / "dataset"
    (root / "meta").mkdir(parents=True, exist_ok=True)
    info = json.loads((a.tier / "meta/info.json").read_text())
    (root / "meta/info.json").write_text(json.dumps(info, indent=1))
    chosen = episode_list(a.tier, a.episodes)
    keep = {m["episode_index"] for m in chosen}
    with (root / "meta/episodes_metadata.jsonl").open("w") as f:
        for m in chosen:
            prompt = f"a {m['object'].replace('_', ' ')}."
            f.write(json.dumps({"episode_index": m["episode_index"], "sequence_id": m["sequence_id"], "object": m["object"],
                                "object_prompt": prompt, "video_key": "observation.images.exo_camera"}) + "\n")
    with (root / "meta/episodes.jsonl").open("w") as f:
        for line in (a.tier / "meta/episodes.jsonl").open():
            if json.loads(line)["episode_index"] in keep:
                f.write(line)
    for m in chosen:
        rel = info["video_path"].format(episode_chunk=m["episode_index"] // info["chunks_size"],
                                        video_key="observation.images.exo_camera", episode_index=m["episode_index"])
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.tier / rel, root / rel)
    print(f"wrote {root} with {len(chosen)} episodes")


# --- body model (container side) ----------------------------------------------------------------


class TorchMHR:
    """The public MHR TorchScript model behind the interface the kit's _to_frames expects of its body."""

    def __init__(self, path: Path, device: str = "cpu"):
        import torch
        self.torch, self.device = torch, device
        self.model = torch.jit.load(str(path), map_location=device).eval()
        self.roles = self._roles()

    def __call__(self, model_params, shape_params, chunk: int = 256):
        torch = self.torch
        params = torch.as_tensor(np.atleast_2d(model_params), dtype=torch.float32, device=self.device)
        shape = torch.as_tensor(np.asarray(shape_params, np.float32).reshape(1, 45), device=self.device)
        verts, joints = [], []
        with torch.no_grad():
            for s in range(0, len(params), chunk):
                p = params[s:s + chunk]
                v, skel = self.model(shape.expand(len(p), 45), p, torch.zeros(len(p), 72, device=self.device), True)
                verts.append(v.double().cpu().numpy())
                joints.append(skel[..., :3].double().cpu().numpy())
        return np.concatenate(verts) / 100.0 @ F, np.concatenate(joints) / 100.0 @ F

    def _roles(self) -> dict[str, np.ndarray]:
        skin = self.model.character_torch.linear_blend_skinning
        idx = skin.skin_indices_flattened.cpu().numpy().astype(np.int64)
        w = skin.skin_weights_flattened.cpu().numpy()
        vert = self._skin_vertex_ids(len(idx))
        parents = self.model.character_torch.skeleton.joint_parents.cpu().numpy().astype(np.int64)
        n_joints = len(parents)
        children = [[] for _ in range(n_joints)]
        for j, p in enumerate(parents):
            if p >= 0:
                children[p].append(j)

        def subtree(j):
            out, stack = [], [j]
            while stack:
                k = stack.pop()
                out.append(k)
                stack += children[k]
            return out

        sizes = np.array([len(subtree(j)) for j in range(n_joints)])
        # a wrist: the root of a subtree of finger joints (no branch of it is itself a large limb), ~20 joints
        wrists = [j for j in range(n_joints) if 12 <= sizes[j] <= 30 and all(sizes[c] <= 6 for c in children[j])]
        if len(wrists) != 2:
            raise RuntimeError(f"expected two wrist joints in the MHR skeleton, found {wrists}")
        dominant = np.zeros(18439, np.int64)
        best = np.zeros(18439)
        for v, j, wt in zip(vert, idx, w):
            if wt > best[v]:
                best[v], dominant[v] = wt, j
        rest, _ = self(np.zeros((1, 204)), np.zeros(45))
        hands = []
        for wrist in wrists:
            members = np.flatnonzero(np.isin(dominant, subtree(wrist)))
            hands.append((rest[0, members, 0].mean(), members[np.linspace(0, len(members) - 1, HAND_POINTS).astype(int)]))
        hands.sort(key=lambda h: -h[0])           # +x first; the kit concatenates left then right
        hand_all = np.concatenate([np.flatnonzero(np.isin(dominant, subtree(w))) for w in wrists])
        non_hand = np.setdiff1d(np.arange(18439), hand_all)
        return {"alignment": non_hand[::4], "body": np.arange(0, 18439, 4),
                "left_hand": hands[0][1], "right_hand": hands[1][1]}

    def _skin_vertex_ids(self, n: int) -> np.ndarray:
        skin = self.model.character_torch.linear_blend_skinning
        for name in ("vert_indices_flattened", "skin_vert_indices_flattened", "vertex_indices_flattened"):
            if hasattr(skin, name):
                return getattr(skin, name).cpu().numpy().astype(np.int64)
        names = [b for b, _ in skin.named_buffers()]
        raise RuntimeError(f"cannot find the skinning vertex indices among {names}")


# --- ground truth (container side) ------------------------------------------------------------


def soma_to_mhr_map(assets: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    def read_obj(path):
        v, f = [], []
        for line in path.open():
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                ids = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                f += [[ids[0], ids[i], ids[i + 1]] for i in range(1, len(ids) - 1)]
        return np.asarray(v), np.asarray(f)

    wv, wf = read_obj(assets / "MHR/SOMA_wrap_lod1.obj")
    bv, _ = read_obj(assets / "MHR/base_body_lod1.obj")
    closest, _, face = trimesh.proximity.closest_point(trimesh.Trimesh(wv, wf, process=False), bv)
    tri = wf[face]
    return tri, trimesh.triangles.points_to_barycentric(wv[tri], closest)


def cmd_gt(a) -> None:
    import torch
    import trimesh
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from soma import SOMALayer
    from soma.units import Unit

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tri, bary = soma_to_mhr_map(a.soma_assets)
    layer = SOMALayer(data_root=str(a.soma_assets), identity_model_type="mhr", device=device,
                      enable_procedural_transforms=False, output_unit=Unit.METERS)
    body = TorchMHR(a.mhr_model, device)
    out, tmp = a.work / "gt", a.work / "gt_tmp"
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    meta = {json.loads(line)["episode_index"]: json.loads(line) for line in (a.work / "raw/episodes_metadata.jsonl").open()}
    for raw in sorted((a.work / "raw").glob("episode_*.npz")):
        ep = int(raw.stem[8:])
        if a.episodes and ep not in a.episodes:
            continue
        stem = out / f"episode_{ep:06d}"
        if stem.with_suffix(".npz").exists():
            print(f"episode {ep}: GT exists, skipped")
            continue
        d = np.load(raw)
        T = len(d["object_visible"])
        pose = torch.as_tensor(d["human_pose"].reshape(T, -1, 3), dtype=torch.float32, device=device)
        verts = []
        with torch.no_grad():
            for s in range(0, T, 128):
                sl = slice(s, s + 128)
                o = layer(pose[sl], torch.as_tensor(d["human_identity_coeffs"][sl], dtype=torch.float32, device=device),
                          scale_params=torch.as_tensor(d["human_scale_params"][sl], dtype=torch.float32, device=device),
                          transl=torch.as_tensor(d["human_translation"][sl], dtype=torch.float32, device=device),
                          apply_correctives=False)
                soma_v = o["vertices"].double().cpu().numpy()
                verts.append(np.einsum("jk,tjkd->tjd", bary, soma_v[:, tri]) @ F)   # MHR topology, OpenCV world
        mhr_v = np.concatenate(verts).astype(np.float32)
        np.save(tmp / f"episode_{ep:06d}_verts.npy", mhr_v)
        fit = tmp / f"episode_{ep:06d}_fit.npz"
        if not fit.exists():
            subprocess.run([sys.executable, str(a.kit / "tools/track1/mesh_to_mhr_params.py"), "--model", str(a.mhr_model),
                            "--input", str(tmp / f"episode_{ep:06d}_verts.npy"), "--output", str(fit)]
                           + (["--model-batch", str(a.model_batch)] if a.model_batch else [])
                           + ["--precision", a.precision], check=True)
        p = np.load(fit)
        vis = d["object_visible"].astype(bool)
        q = d["object_pose"][:, 3:7]
        R = np.tile(np.eye(3), (T, 1, 1))
        R[vis] = Rotation.from_quat(q[vis][:, [1, 2, 3, 0]]).as_matrix()
        t = d["object_pose"][:, :3].astype(np.float64)
        filled = np.flatnonzero(vis)
        nearest = filled[np.abs(np.arange(T)[:, None] - filled[None]).argmin(1)]   # pad hidden frames (never scored)
        R, t = R[nearest], t[nearest]
        mesh = trimesh.load(raw.with_name(f"episode_{ep:06d}_object.glb"), force="mesh")
        surface = cKDTree(np.asarray(mesh.sample(4000)))
        hands, _ = body(np.concatenate([p["pose"], np.broadcast_to(p["scales"], (T, 68))], 1), p["shape"])
        hands = hands[:, np.concatenate([body.roles["left_hand"], body.roles["right_hand"]])]
        gap = np.array([surface.query((hands[i] - t[i]) @ R[i])[0].min() for i in range(T)])
        touch = np.flatnonzero((gap < CONTACT_M) & vis)
        if len(touch) == 0:
            print(f"episode {ep}: the hands never come within {CONTACT_M * 100:.0f} cm of the object; skipped")
            continue
        span = np.arange(touch[0], touch[-1] + 1)
        scored = span[vis[span]]
        np.savez(stem.with_suffix(".npz"), pose=p["pose"], scales=p["scales"], shape=p["shape"], object_rotation=R,
                 object_translation=t, object_scale=np.float64(1.0), scored_frames=scored,
                 fit_error_mm=p["per_frame_vertex_error_mm"])
        shutil.copyfile(raw.with_name(f"episode_{ep:06d}_object.glb"), f"{stem}_object.glb")
        print(f"episode {ep} ({meta[ep]['object']}): {T} frames, scored {len(scored)} ({scored[0]}..{scored[-1]}), "
              f"MHR fit error {np.median(p['per_frame_vertex_error_mm']):.1f} mm median")


# --- score (container side) -----------------------------------------------------------------------


def episode_metrics_gpu(ms, pred: dict, target: dict, frames: np.ndarray) -> dict[str, float]:
    """ms.episode_metrics with its Chamfer series on the GPU (the kit's metric code takes torch tensors);
    the acceleration part is the kit's own, unchanged, on the returned arrays."""
    import torch
    if not torch.cuda.is_available():
        return ms.episode_metrics(pred, target, frames, None)
    to = lambda d: {k: torch.as_tensor(v, dtype=torch.float64, device="cuda") for k, v in d.items()}
    series = ms.mhr_table3_metric_series(to(pred), to(target), body_joint_indices=None)
    series = {k: v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for k, v in series.items()}
    transform = ms.fit_similarity_transform(pred["mhr_vertices"][0], target["mhr_vertices"][0])
    pred_joints = ms._select_body_joints(ms.apply_similarity_transform(pred["mhr_joints"], transform), None)
    target_joints = ms._select_body_joints(target["mhr_joints"], None)
    pred_translation = ms.apply_similarity_transform(pred["object_translation"], transform)
    acc_h, acc_o = [], []
    for part in ms.stretches(frames):
        acc_h.append(ms.acceleration_error_per_frame(pred_joints[part], target_joints[part]))
        acc_o.append(ms.acceleration_error_per_frame(pred_translation[part], target["object_translation"][part]))
    series["acc_h_cm"] = np.concatenate(acc_h) * 100.0
    series["acc_o_cm"] = np.concatenate(acc_o) * 100.0
    return {key: float(np.mean(value)) for key, value in series.items()}



def kit_modules(kit: Path):
    sys.path.insert(0, str(kit))
    sys.path.insert(0, str(kit / "tools"))
    from v2dlb import mhr_submission as ms
    from v2dlb.mesh_budget import budget_mesh
    return ms, budget_mesh


def episode_arrays(ms, budget_mesh, body: TorchMHR, npz: Path, frames: np.ndarray, seed: int, budget=(4096, 4096)):
    """The kit's per-episode arrays (what _to_frames builds from a submission) plus the scene for penetration."""
    d = np.load(npz)
    mesh_v, mesh_f = budget_mesh(Path(str(npz).replace(".npz", "_object.glb")), *budget)
    mesh_f = mesh_f.astype(np.int64)
    pose = np.asarray(d["pose"], float)[frames]
    params = np.concatenate([pose, np.broadcast_to(d["scales"], (len(pose), 68))], 1)
    vertices, joints = body(params, d["shape"])
    R = np.asarray(d["object_rotation"], float)[frames]
    t = np.asarray(d["object_translation"], float)[frames]
    s = float(np.asarray(d["object_scale"]).reshape(()))
    faces = ms._mesh_faces(mesh_f.astype(float), len(mesh_v))
    local = ms.sample_mesh_surface(mesh_v, faces, len(body.roles["body"]), seed)
    arrays = {"mhr_vertices": vertices[:, body.roles["alignment"]],
              "mhr_joints": joints[:, list(ms.MHR_TABLE3_BODY_JOINT_INDICES)],
              "human_surface_points": vertices[:, body.roles["body"]],
              "object_surface_points": s * np.einsum("tij,pj->tpi", R, local) + t[:, None],
              "object_translation": t}
    scene = {"hands": vertices[:, np.concatenate([body.roles["left_hand"], body.roles["right_hand"]])],
             "mesh_vertices": mesh_v, "mesh_faces": faces, "rotation": R, "translation": t, "scale": s,
             "object_local": local}
    return arrays, scene


def cmd_score(a) -> None:
    ms, budget_mesh = kit_modules(a.kit)
    budget = (4096, 4096) if a.mesh_budget is None else tuple(a.mesh_budget)
    body = TorchMHR(a.mhr_model)
    arrays_for = lambda npz, frames, seed: episode_arrays(ms, budget_mesh, body, npz, frames, seed, budget)

    rows = []
    for gt_npz in sorted((a.work / "gt").glob("episode_*.npz")):
        ep = int(gt_npz.stem[8:])
        pred_npz = a.pred / gt_npz.name
        if not pred_npz.exists():
            print(f"episode {ep}: no prediction in {a.pred}")
            continue
        frames = np.load(gt_npz)["scored_frames"]
        target, _ = arrays_for(gt_npz, frames, ep)
        pred, scene = arrays_for(pred_npz, frames, ep)
        m = episode_metrics_gpu(ms, pred, target, frames)
        m["interpenetration_cm"] = ms.episode_penetration(pred, scene, target)
        rows.append((ep, m))
        print(f"episode {ep:3d}: " + "  ".join(f"{k} {m[k]:.3f}" for k in ("cd_h_cm", "cd_o_cm", "acc_h_cm", "acc_o_cm",
                                                                            "interpenetration_cm")))
    if rows:
        keys = ("cd_h_cm", "cd_o_cm", "acc_h_cm", "acc_o_cm", "interpenetration_cm")
        mean = {k: float(np.mean([m[k] for _, m in rows])) for k in keys}
        print(f"MEAN over {len(rows)}: " + "  ".join(f"{k} {mean[k]:.3f}" for k in keys))
        if a.out:
            a.out.write_text(json.dumps({"pred": str(a.pred), "mean": mean, "episodes": {str(e): m for e, m in rows}}, indent=1))


# --- decompose (container side) -------------------------------------------------------------------
#
# CD-H and CD-O are taken after one Sim(3) fitted on the human at the first scored frame. Each row below removes
# one error source (re-fitting that transform, or swapping in one true quantity) and re-measures the Chamfer
# distance, so the drop from the official number is that source's share. Points are rows: x' = s * x @ R + t.


def sim3_batch(src, dst):
    """Umeyama per batch item, the kit's fit_similarity_transform convention: dst ~ s * src @ R + t."""
    import torch
    ms_, md = src.mean(1, keepdim=True), dst.mean(1, keepdim=True)
    xs, xd = src - ms_, dst - md
    u, sv, vh = torch.linalg.svd(xs.transpose(1, 2) @ xd)
    corr = torch.ones_like(sv)
    corr[:, -1] = torch.sign(torch.linalg.det(u @ vh))
    R = (u * corr[:, None]) @ vh
    s = (sv * corr).sum(-1) / (xs * xs).sum((1, 2))
    t = md[:, 0] - s[:, None] * (ms_[:, 0, None] @ R)[:, 0]
    return s, R, t


def sim3_apply(x, s, R, t):
    """x (T, N, 3) with one transform per frame (s (T,), R (T,3,3), t (T,3)) or one for all (batch of 1)."""
    return s[:, None, None] * (x @ R) + t[:, None]


def chamfer_series(p, g, batch: int = 8):
    """The kit's symmetric Chamfer per frame (mean nearest distance both ways, metres), in float32."""
    import torch
    out = []
    for i in range(0, len(p), batch):
        c = g[i:i + batch].mean(1, keepdim=True)                 # centred, so float32 keeps millimetres
        d = torch.cdist((p[i:i + batch] - c).float(), (g[i:i + batch] - c).float())
        out.append(d.min(2).values.mean(1) + d.min(1).values.mean(1))
    return torch.cat(out).double()


def shape_register(src, dst, similarity: bool, iters: int = 40):
    """ICP of one centred point set onto another from the 24 axis-aligned rotations; the best Chamfer and its
    transform. Measures how far the predicted mesh's shape is from the true one, whatever the pose."""
    import itertools
    import torch
    inits = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = torch.zeros(3, 3, dtype=src.dtype)
            m[range(3), perm] = torch.tensor(signs, dtype=src.dtype)
            if torch.linalg.det(m) > 0:
                inits.append(m)
    best = (float("inf"), None, None)
    for R in inits:
        s = torch.ones(1, dtype=src.dtype)
        for _ in range(iters):
            moved = s * src @ R
            nn = torch.cdist(moved.float(), dst.float()).argmin(1)
            s_, R_, _ = sim3_batch(src[None], dst[nn][None])
            R, s = R_[0], (s_ if similarity else s)
        cd = float(chamfer_series((s * src @ R)[None], dst[None])[0])
        if cd < best[0]:
            best = (cd, float(s), R)
    return best


def rotation_angle_deg(Ra, Rb):
    import torch
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def episode_decompose(ms, budget_mesh, body, gt_npz: Path, pred_npz: Path, ep: int) -> dict[str, float]:
    import torch
    frames = np.load(gt_npz)["scored_frames"]
    target, tscene = episode_arrays(ms, budget_mesh, body, gt_npz, frames, ep)
    pred, pscene = episode_arrays(ms, budget_mesh, body, pred_npz, frames, ep)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    Ap, Ag = T(pred["mhr_vertices"]), T(target["mhr_vertices"])
    Hp, Hg = T(pred["human_surface_points"]), T(target["human_surface_points"])
    Op, Og = T(pred["object_surface_points"]), T(target["object_surface_points"])
    n = len(frames)
    r = {"frames": float(n)}

    # the official transform, from the first scored frame
    s0, R0, t0 = sim3_batch(Ap[:1], Ag[:1])
    official = lambda x: sim3_apply(x, s0.expand(len(x)), R0.expand(len(x), 3, 3), t0.expand(len(x), 3))
    Ha, Oa, Aa = official(Hp), official(Op), official(Ap)
    r["cd_h"] = chamfer_series(Ha, Hg).mean().item() * 100
    r["cd_o"] = chamfer_series(Oa, Og).mean().item() * 100
    r["sim3_scale"] = s0.item()

    # human: (1) the best single transform over the whole episode instead of the first frame's
    sg, Rg, tg = sim3_batch(Ap.reshape(1, -1, 3), Ag.reshape(1, -1, 3))
    glob = lambda x: sim3_apply(x, sg.expand(n), Rg.expand(n, 3, 3), tg.expand(n, 3))
    r["cd_h|best_one_sim3"] = chamfer_series(glob(Hp), Hg).mean().item() * 100
    r["cd_o|best_one_sim3"] = chamfer_series(glob(Op), Og).mean().item() * 100
    # (2) first-frame transform, then each frame's body moved onto the true body's centre (root drift removed)
    shift = (Ag.mean(1) - Aa.mean(1))[:, None]
    r["root_err_cm_first"] = shift[0].norm().item() * 100
    r["root_err_cm_mean"] = shift.norm(dim=-1).mean().item() * 100
    r["cd_h|root_fixed"] = chamfer_series(Ha + shift, Hg).mean().item() * 100
    r["cd_o|root_fixed"] = chamfer_series(Oa + shift, Og).mean().item() * 100
    # (3) a transform per frame: what is left is body pose and shape; the object then carries only its error
    #     relative to the body
    sf, Rf, tf = sim3_batch(Ap, Ag)
    r["cd_h|per_frame_sim3"] = chamfer_series(sim3_apply(Hp, sf, Rf, tf), Hg).mean().item() * 100
    r["cd_o|per_frame_sim3"] = chamfer_series(sim3_apply(Op, sf, Rf, tf), Og).mean().item() * 100
    r["body_rot_drift_deg_mean"] = rotation_angle_deg(Rf, R0.expand(n, 3, 3)).mean().item()
    r["body_scale_drift_mean"] = (sf / s0 - 1).abs().mean().item()

    # object: (4) placed at the true centre each frame (shape, size and rotation errors remain)
    oshift = (Og.mean(1) - Oa.mean(1))[:, None]
    r["obj_pos_err_cm_first"] = oshift[0].norm().item() * 100
    r["obj_pos_err_cm_mean"] = oshift.norm(dim=-1).mean().item() * 100
    r["obj_pos_err_cm_rel_body"] = (Og.mean(1) - sim3_apply(Op, sf, Rf, tf).mean(1)).norm(dim=-1).mean().item() * 100
    r["cd_o|pos_fixed"] = chamfer_series(Oa + oshift, Og).mean().item() * 100
    # (5) the true object at our centre: only the position error remains
    r["cd_o|only_pos_err"] = chamfer_series(Og - oshift, Og).mean().item() * 100

    # (6) shape alone: our mesh, at the size the transform gives it, registered onto the true mesh
    lp = T(pscene["object_local"]) * pscene["scale"] * s0.item()
    lg = T(tscene["object_local"])
    lp, lg = lp - lp.mean(0), lg - lg.mean(0)
    rms = lambda x: x.norm(dim=-1).pow(2).mean().sqrt().item()
    r["obj_size_ratio"] = rms(lp) / rms(lg)
    cd_rigid, _, A = shape_register(lp, lg, similarity=False)
    cd_scaled, best_s, _ = shape_register(lp, lg, similarity=True)
    r["cd_o|shape_rigid"], r["cd_o|shape_scaled"] = cd_rigid * 100, cd_scaled * 100
    r["obj_best_scale"] = best_s
    # (7) true rotation (through the registration A) at our position: shape, size and position errors remain
    Rp = R0[0].T @ T(pscene["rotation"])                         # our object rotation in the aligned world
    Rt = T(tscene["rotation"])
    rot_true = torch.einsum("tij,pj->tpi", Rt, lp @ A)         # our shape, posed by the true rotation
    r["cd_o|rot_fixed"] = chamfer_series(rot_true + Oa.mean(1)[:, None], Og).mean().item() * 100
    # rotation error angle, our rotation against the true one composed with the registration (meaningless for
    # symmetric objects; the Chamfer rows are not)
    ang = rotation_angle_deg(Rp, Rt @ A.T[None])
    r["obj_rot_err_deg_median"] = ang.median().item()
    r["obj_rot_err_gt90_frac"] = (ang > 90).double().mean().item()
    return r


def cmd_decompose(a) -> None:
    ms, budget_mesh = kit_modules(a.kit)
    body = TorchMHR(a.mhr_model)
    rows = {}
    for gt_npz in sorted((a.work / "gt").glob("episode_*.npz")):
        ep = int(gt_npz.stem[8:])
        pred_npz = a.pred / gt_npz.name
        if (a.episodes and ep not in a.episodes) or not pred_npz.exists():
            continue
        rows[ep] = r = episode_decompose(ms, budget_mesh, body, gt_npz, pred_npz, ep)
        print(f"episode {ep}:")
        for k, v in r.items():
            print(f"  {k:28s} {v:8.3f}")
        sys.stdout.flush()
    if rows:
        keys = next(iter(rows.values())).keys()
        mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in keys}
        print(f"MEAN over {len(rows)}:")
        for k, v in mean.items():
            print(f"  {k:28s} {v:8.3f}")
        if a.out:
            a.out.write_text(json.dumps({"pred": str(a.pred), "mean": mean, "episodes": {str(e): r for e, r in rows.items()}},
                                        indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("export", "dataset", "gt", "score", "decompose"):
        p = sub.add_parser(name)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--episodes", type=int, nargs="*")
        if name in ("export", "dataset"):
            p.add_argument("--tier", type=Path, required=True, help="track_2/tier_1_multiview_caption")
        if name in ("gt", "score", "decompose"):
            p.add_argument("--kit", type=Path, required=True, help="v2d_submission_kit folder")
            p.add_argument("--mhr-model", type=Path, required=True)
        if name == "gt":
            p.add_argument("--soma-assets", type=Path, required=True, help="robotic_grounding .../assets/body_models/soma")
            p.add_argument("--model-batch", type=int, default=None,
                           help="mesh_to_mhr_params.py --model-batch: smaller uses less GPU memory (e.g. next to pipeline runs)")
            p.add_argument("--precision", default="float64", choices=["float64", "float32"],
                           help="mesh_to_mhr_params.py --precision: float32 is many times faster on consumer GPUs")
        if name in ("score", "decompose"):
            p.add_argument("--pred", type=Path, required=True, help="folder of Track 1 episode NPZs + _object meshes")
            p.add_argument("--out", type=Path, default=None, help="write the scores as JSON")
        if name == "score":
            p.add_argument("--mesh-budget", type=int, nargs=2, default=None, help="faces vertices (default 4096 4096, the Track 1 sample)")
    a = ap.parse_args()
    {"export": cmd_export, "dataset": cmd_dataset, "gt": cmd_gt, "score": cmd_score, "decompose": cmd_decompose}[a.cmd](a)


if __name__ == "__main__":
    main()
