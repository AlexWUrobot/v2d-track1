"""Turn a Tier 3 CARI4D reconstruction into the raw SOMA folder soma_to_g1.py reads, plus the packer's
frame reference.

Inputs per episode: reconstruction/data/track2_tier3/recon_npz/episode_XXXXXX.npz (Track 1 converter:
MHR pose[T,136], scales[68], shape[45]; object R,t for CARI4D's re-centred mesh, OpenCV camera frame)
and the floor alignment from floor_align.py. Conventions:

* The Track 2 world is the exo camera frame up to a small offset (checked against Tier 2); the released
  ground plane fixes the remaining floor tilt and height: x_world = Q @ x_cam.
* CARI4D tracks the released mesh after a rigid re-centring (dst = A src + b, recovered exactly from the
  shared vertices); the scored pose is for the released mesh frame: R' = R A, t' = R b + t.
* The body: verts_cam = diag(1,-1,-1) @ MHR(shape, [pose, scales]) / 100 (the Track 1 converter), and
  the SOMA world is diag(1,-1,-1) of the OpenCV world (soma_to_g1.py), so MHR's native output, rotated
  by F Q F, is already in the SOMA world. SOMA-X PoseInversion turns those vertices into SOMA poses.

    python scripts/tier3_to_soma.py --episode 0 --recon <reconstruction>/data/track2_tier3 \
        --tier-root <data>/track_2/tier_1_multiview_caption --floor work/tier3/ep000_floor.json \
        --mhr-model <reconstruction>/data/weights/mhr_official/mhr_model.pt --out work/tier3
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

F = np.diag([1.0, -1.0, -1.0])


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """dst ~= A src + b for corresponding vertices; returns A, b and the max residual (m)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - mu_d).T @ (src - mu_s))
    A = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    b = mu_d - A @ mu_s
    return A, b, float(np.linalg.norm(src @ A.T + b - dst, axis=1).max())


def mhr_vertices_cm(mhr_path: Path, pose: np.ndarray, scales: np.ndarray, shape: np.ndarray) -> torch.Tensor:
    """MHR native, positioned vertices in centimetres, as the Track 1 converter decodes them."""
    mhr = torch.jit.load(str(mhr_path), map_location="cpu").eval()
    n = len(pose)
    full = torch.as_tensor(np.concatenate([pose, np.broadcast_to(scales, (n, 68))], 1), dtype=torch.float32)
    sh = torch.as_tensor(np.broadcast_to(shape, (n, 45)).copy(), dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([mhr(sh[a:a + 128], full[a:a + 128], torch.zeros(len(full[a:a + 128]), 72), True)[0]
                          for a in range(0, n, 128)])


def soma_inversion(verts_cm: torch.Tensor, shape: np.ndarray, scales: np.ndarray, bone_flex: np.ndarray,
                   soma_root: Path, device: str) -> dict:
    """SOMA-X PoseInversion as in reconstruction's export_soma.py, on the repo's pinned SOMA assets."""
    from soma import SOMALayer
    from soma.geometry.rig_utils import remove_joint_orient_local
    from soma.geometry.transforms import matrix_to_rotvec
    from soma.pose_inversion import PoseInversion
    from soma.units import Unit

    soma = SOMALayer(data_root=str(soma_root), identity_model_type="mhr", device=device, mode="warp",
                     output_unit=Unit.CENTIMETERS, enable_procedural_transforms=False)
    inv = PoseInversion(soma, low_lod=True)
    n = len(verts_cm)
    ic = torch.as_tensor(np.broadcast_to(shape, (n, 45)).copy(), dtype=torch.float32, device=device)
    sp = torch.as_tensor(np.broadcast_to(scales, (n, 68)).copy(), dtype=torch.float32, device=device)
    bl = torch.as_tensor(bone_flex, dtype=torch.float32, device=device)
    rots, transl, errs = [], [], []
    for a in range(0, n, 64):
        b = min(a + 64, n)
        inv.prepare_identity(ic[a:b], sp[a:b], kwargs={"bone_length_flexibles": bl[a:b]})
        r = inv.fit(verts_cm[a:b].to(device), body_iters=2, finger_iters=0, full_iters=1, lie_iters=3,
                    lie_lambda=1e-1, autograd_iters=0, leaf_weight=1.0, batch_size=None)
        rots.append(r["rotations"].cpu()); transl.append(r["root_translation"].cpu()); errs.append(r["per_vertex_error"].cpu())
    rotations = torch.cat(rots)
    dev = soma._t_pose_orient.device
    rel = remove_joint_orient_local(rotations.to(dev), soma._t_pose_orient, soma._t_pose_orient_parent_T)
    poses = matrix_to_rotvec(rel.reshape(-1, 3, 3)).reshape(rotations.shape[0], rotations.shape[1], 3).cpu().numpy()
    names = [str(x) for x in soma.rig_data["joint_names"]]
    # keep_root=False, as soma.io.save_soma_npz writes it and the Track 2 release stores it: drop the
    # virtual Root (index 0) so Hips carries the global orientation (77 joints)
    poses, names = poses[:, 1:], names[1:]
    return {"poses": poses, "transl_m": torch.cat(transl).numpy() / 100.0, "joint_names": names,
            "error_cm": float(torch.cat(errs).mean())}


def clean_object(pose: np.ndarray, median: int, sigma: float) -> np.ndarray:
    """Remove CARI4D's frame-to-frame shake from the object path, from the reconstruction alone.

    A median filter on position removes single-frame spikes, then a Gaussian on position and on
    hemisphere-aligned quaternions smooths the rest. median 15 / sigma 5 brings the mean jitter to
    the clean multi-view captions' level (0.08 vs 0.07 cm/frame^2). A jump filter (v2d_track3) cut
    real fast motion such as a bat swing, and a contact-gated stationarity prior held carried objects
    still because the reconstructed hands sit several cm off them; both made the path worse.
    """
    from scipy.ndimage import gaussian_filter1d, median_filter

    out = pose.copy()
    pos = median_filter(pose[:, :3, 3], size=(median, 1), mode="nearest")
    out[:, :3, 3] = gaussian_filter1d(pos, sigma, axis=0, mode="nearest")
    q = Rotation.from_matrix(pose[:, :3, :3]).as_quat()
    for t in range(1, len(q)):                      # one hemisphere, so averaging is meaningful
        if q[t] @ q[t - 1] < 0:
            q[t] = -q[t]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    out[:, :3, :3] = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    return out


HAND_SPEC = Path(__file__).resolve().parents[2] / \
    "reconstruction/modules/v2d_cari4d/lib/cari4d/lib_mhr/assets/mhr_hand_surface_spec.npz"


def snap_object(pose: np.ndarray, hands_cv: np.ndarray, surface: np.ndarray, reach_m: float = 0.20,
                moving_m: float = 0.03, blend: float = 8.0) -> tuple[np.ndarray, dict]:
    """Translate the object onto the nearer hand while it is being moved, so a robot can carry it.

    CARI4D places the hands several cm (often more) off a carried object; trained on that, policies
    learn to swat at an object that seems to move by itself. During grasp segments (the object's own
    path moves more than `moving_m` within half a second and a hand is within `reach_m`) the object is
    shifted by the closest hand-to-surface vector; the shift is Gaussian-blended so it ramps in and
    out, and is zero outside grasps. hands_cv: (T, 2, H, 3) hand surface vertices, OpenCV world (m).
    """
    from scipy.ndimage import gaussian_filter1d, median_filter
    from scipy.spatial import cKDTree

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v2d_track3" / "scripts"))
    from stationarity import PriorConfig, pad_and_fill

    T = len(pose)
    vec, gap = np.zeros((T, 3)), np.full(T, np.inf)
    for t in range(T):
        tree = cKDTree(surface @ pose[t, :3, :3].T + pose[t, :3, 3])
        for side in range(2):
            dist, idx = tree.query(hands_cv[t, side])
            i = int(np.argmin(dist))
            if dist[i] < gap[t]:
                gap[t] = dist[i]
                vec[t] = hands_cv[t, side, i] - tree.data[idx[i]]
    med = median_filter(pose[:, :3, 3], size=(15, 1), mode="nearest")
    half = 7
    travel = np.zeros(T)
    travel[half:T - half] = np.linalg.norm(med[2 * half:] - med[:T - 2 * half], axis=1)
    grasp = pad_and_fill((travel > moving_m) & (gap < reach_m), PriorConfig(pad_frames=5, min_still_frames=10))
    shift = np.where(grasp[:, None], vec, 0.0)
    shift = gaussian_filter1d(shift, blend, axis=0, mode="nearest")
    out = pose.copy()
    out[:, :3, 3] += shift
    return out, {"grasp_frames": int(grasp.sum()), "gap_median_cm": float(np.median(gap) * 100),
                 "shift_mean_cm": float(np.linalg.norm(shift, axis=1)[grasp].mean() * 100) if grasp.any() else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--recon", type=Path, required=True, help="reconstruction/data/track2_tier3")
    ap.add_argument("--tier-root", type=Path, required=True, help="released tier folder (meta, mesh, ground_plane)")
    ap.add_argument("--floor", type=Path, required=True)
    ap.add_argument("--mhr-model", type=Path, required=True)
    ap.add_argument("--soma-root", type=Path, default=Path(__file__).resolve().parents[2]
                    / "robotic_grounding/source/robotic_grounding/robotic_grounding/assets/body_models/soma")
    ap.add_argument("--out", type=Path, required=True, help="work/tier3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--clean", action="store_true", help="median + Gaussian smoothing of the object path")
    ap.add_argument("--median", type=int, default=15, help="median filter on object position, frames")
    ap.add_argument("--sigma", type=float, default=5.0, help="Gaussian smoothing of the object path, frames")
    ap.add_argument("--snap", action="store_true", help="move the object onto the nearer hand while it is carried")
    ap.add_argument("--align-first-frame", type=Path, metavar="TIER1_ROOT",
                    help="translate the scene so the object's first visible frame matches Tier 1 (allowed for Tier 3)")
    args = ap.parse_args()

    ep = args.episode
    meta = next(r for r in map(json.loads, (args.tier_root / "meta/episodes_metadata.jsonl").open())
                if r["episode_index"] == ep)
    rec = np.load(args.recon / "recon_npz" / f"episode_{ep:06d}.npz")
    Q = np.asarray(json.loads(args.floor.read_text())["rotation"])

    # object: released mesh frame, floor-corrected world
    released = trimesh.load(args.recon / "objects" / meta["object"] / "object_scaled_4k.glb", force="mesh").vertices
    tracked = trimesh.load(args.recon / "recon_npz" / f"episode_{ep:06d}_object.glb", force="mesh").vertices
    A, b, residual = rigid_fit(released, tracked)
    if residual > 1e-3:
        raise SystemExit(f"episode {ep}: CARI4D mesh is not a rigid copy of the released mesh ({residual * 1000:.1f} mm)")
    R, t = rec["object_rotation"], rec["object_translation"]
    T = len(R)
    pose = np.tile(np.eye(4), (T, 1, 1))
    pose[:, :3, :3] = np.einsum("ij,tjk->tik", Q, R @ A)
    pose[:, :3, 3] = (np.einsum("tij,j->ti", R, b) + t) @ Q.T

    # human: MHR -> SOMA-X in the floor-corrected SOMA world
    verts = mhr_vertices_cm(args.mhr_model, rec["pose"], rec["scales"], rec["shape"])
    Qs = torch.as_tensor(F @ Q @ F, dtype=torch.float32)
    verts = verts @ Qs.T
    if args.clean:
        pose = clean_object(pose, args.median, args.sigma)
    shift = np.zeros(3)
    if args.align_first_frame:
        # Organisers' ruling for Tier 3: a rigid alignment to the first frame of the Tier 1 trajectory
        # is allowed. Only the translation is used: CARI4D's first-frame rotation of symmetric objects
        # is often far off, and rotating the whole scene by it made the paths worse (70 vs 39 cm MPPE).
        import pyarrow.parquet as pq
        clean = np.asarray(pq.read_table(args.align_first_frame / f"data/chunk-000/episode_{ep:06d}.parquet",
                                         columns=["observation.object.pose"]).column(0).to_pylist())
        first = int(np.argmax(np.linalg.norm(clean[:, 3:], axis=1) > 1e-6))   # first visible frame
        shift = clean[first, :3] - pose[first, :3, 3]
        pose[:, :3, 3] += shift
        verts = verts + torch.as_tensor(F @ shift * 100.0, dtype=verts.dtype)   # same shift, SOMA world cm
    snap = None
    if args.snap:
        idx = np.load(HAND_SPEC)["vertex_indices"]                               # (2, H) left, right
        hands_cv = (verts[:, idx.reshape(-1)].numpy() / 100.0) @ F.T             # SOMA world cm -> OpenCV m
        pose, snap = snap_object(pose, hands_cv.reshape(T, 2, -1, 3), released)
    soma = soma_inversion(verts, rec["shape"], rec["scales"], rec["pose"][:, 130:136], args.soma_root, args.device)

    dst = args.out / "soma_raw" / meta["sequence_id"]
    (dst / "reconstructed_mesh").mkdir(parents=True, exist_ok=True)
    np.savez(dst / "soma_params.npz", poses=soma["poses"].astype(np.float32), transl=soma["transl_m"].astype(np.float32),
             joint_names=np.array(soma["joint_names"]), identity_model_type=np.array("mhr"),
             identity_coeffs=np.broadcast_to(rec["shape"], (T, 45)).astype(np.float32),
             scale_params=np.broadcast_to(rec["scales"], (T, 68)).astype(np.float32),
             bone_length_flexibles=rec["pose"][:, 130:136].astype(np.float32),
             unit=np.array("meters"), keep_root=np.array(False))
    np.save(dst / "poses.npy", pose)
    shutil.copyfile(args.tier_root / meta["ground_plane"], dst / "ground_plane.json")
    shutil.copyfile(args.tier_root / meta["mesh"], dst / "reconstructed_mesh" / "output_aligned.glb")
    (dst / "episode.json").write_text(json.dumps({**meta, "source": "tier3_cari4d", "soma_inversion_error_cm": soma["error_cm"],
                                                  "cleaned": {"median": args.median, "sigma": args.sigma} if args.clean else None,
                                                  "first_frame_shift_m": shift.tolist(), "snap": snap},
                                                 indent=2))

    ref = args.out / "frame_references"
    ref.mkdir(parents=True, exist_ok=True)
    quat_xyzw = Rotation.from_matrix(pose[:, :3, :3]).as_quat()
    np.savez(ref / f"episode_{ep:06d}.npz", episode_index=np.int64(ep), coordinate_frame=np.array("released_track2_world"),
             frame_index=np.arange(T, dtype=np.int64),
             pose_xyzw=np.concatenate([pose[:, :3, 3], quat_xyzw], 1)[:, None, :].astype(np.float64))
    print(f"episode {ep} -> {dst} ({T} frames, SOMA inversion error {soma['error_cm']:.2f} cm)")


if __name__ == "__main__":
    main()
