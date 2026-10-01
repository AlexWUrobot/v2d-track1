"""Convert one CARI4D result (refined.pth) into a V2D Challenge Track 1 episode NPZ + object mesh.

Runs inside the v2d_cari4d image (needs torch, the SAM 3D Body MHR head and CARI4D's lib_mhr):

    docker run --rm --runtime=nvidia --gpus all -v <repo>/reconstruction:/r -w /r v2d_cari4d \
        python scripts/track1/cari4d_to_v2d_track1.py \
            --refined data/track1/ep016/cari4d/episode_000016/inference/refined.pth \
            --aligned_mesh data/track1/ep016/cari4d/episode_000016/export/episode_000016/object_mesh/output_aligned.glb \
            --mhr_assets data/weights/cari4d/sam3d_body \
            --episode 16 --out_dir data/track1/submission_episodes

Writes <out_dir>/episode_<N:06d>.npz (pose [T,136], scales [68], shape [45], object_rotation [T,3,3],
object_translation [T,3], object_scale ()) and <out_dir>/episode_<N:06d>_object.glb, in the Track 1 frame:
metres, verts = diag(1,-1,-1) @ MHR(shape, model_params, expr=0) / 100 (see the submission kit's
tools/track1/MESH_TO_MHR_PARAMS.md and v2dlb/mhr_submission.py).

The conversion is exact, not a fit: CARI4D decodes its body through SAM 3D Body's MHRHead, which builds
model_params = [global_trans * 10, global_rot, body_pose(+hands), scales] and feeds MHR with zero translation;
CARI4D then adds its metric translation after the same diag(1,-1,-1) flip. Folding that translation into the
root parameters gives model_params the scorer's MHR decodes to the same body. Both are checked numerically.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import trimesh

import roma
from lib_mhr.mhr_layer import MHRParametricBackend
from lib_mhr.rotations import rot6d_to_rotmat
from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_body

FLIP = (1.0, -1.0, -1.0)


def cari4d_model_params(head, pr: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    """CARI4D params -> (model_params [T,204] with root translation, shape [T,45]), as MHRLayer decodes them."""
    t = lambda k: torch.as_tensor(pr[k], dtype=torch.float32, device=device)
    n = len(pr["mhr_trans"])
    global_rot = roma.rotmat_to_euler("ZYX", rot6d_to_rotmat(t("mhr_global_rot6d")))
    body = compact_cont_to_model_params_body(t("mhr_body_pose_cont"))
    _, model_params = head.mhr_forward(global_trans=torch.zeros(n, 3, device=device), global_rot=global_rot,
                                       body_pose_params=body, hand_pose_params=t("mhr_hand"),
                                       scale_params=t("mhr_scale"), shape_params=t("mhr_shape"),
                                       expr_params=t("mhr_face"), return_model_params=True)
    flip = torch.tensor(FLIP, device=device)
    model_params = model_params.clone()
    model_params[:, :3] += 10.0 * flip * t("mhr_trans")      # MHRHead: model translation = metres * 10
    return model_params, t("mhr_shape")


def episode_constant(values: np.ndarray, name: str, tol: float) -> np.ndarray:
    spread = float(np.abs(values - values[0]).max())
    print(f"  {name}: max per-frame deviation {spread:.2e}")
    if spread > tol:
        print(f"  WARNING {name} varies over the episode (>{tol}); submitting the per-frame median")
    return np.median(values, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refined", type=Path, required=True)
    ap.add_argument("--aligned_mesh", type=Path, required=True, help="CARI4D export object_mesh/output_aligned.glb")
    ap.add_argument("--mhr_assets", type=Path, required=True, help="CARI4D weights sam3d_body directory")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    d = torch.load(args.refined, map_location="cpu", weights_only=False)
    pr = {k: np.asarray(v) for k, v in d["pr"].items()}
    frames = [int(m["src_frame"]) for m in d["frame_meta"]]
    if frames != list(range(len(frames))):
        raise SystemExit(f"refined.pth frames are not 0..T-1 video frames: {frames[:5]}...")
    print(f"episode {args.episode}: {len(frames)} frames from {args.refined}")

    backend = MHRParametricBackend(mhr_assets_root=args.mhr_assets, device=str(device))
    head = backend._ensure_head(device)
    with torch.no_grad():
        model_params, shape = cari4d_model_params(head, pr, device)
        mp = model_params.cpu().double().numpy()
        shape_np = shape.cpu().double().numpy()
        scales = episode_constant(mp[:, 136:], "scales", 1e-5)
        shape_c = episode_constant(shape_np, "shape", 1e-5)
        pose = mp[:, :136]

        # --- check 1: the scorer's decode of what we submit == CARI4D's own body -------------------------
        cari4d_verts = backend.vertices_only({k: torch.as_tensor(v, device=device) for k, v in pr.items()
                                              if k.startswith("mhr_")}).cpu().double().numpy()
        mhr = torch.jit.load(str(backend.mhr_model_path), map_location=device).eval()
        flip = torch.tensor(FLIP, device=device, dtype=torch.float32)
        full = torch.as_tensor(np.concatenate([pose, np.broadcast_to(scales, (len(pose), 68))], 1),
                               dtype=torch.float32, device=device)
        sh = torch.as_tensor(shape_c, dtype=torch.float32, device=device).expand(len(pose), -1).contiguous()
        verts, _ = mhr(sh, full, torch.zeros(len(pose), 72, device=device), True)
        scorer_verts = (verts / 100.0 * flip).cpu().double().numpy()
        err = np.linalg.norm(scorer_verts - cari4d_verts, axis=-1)
        print(f"  body check (scorer MHR vs CARI4D vertices, expr=0 vs CARI4D face): "
              f"mean {err.mean() * 1000:.2f} mm, max {err.max() * 1000:.2f} mm, "
              f"height {np.ptp(scorer_verts[0, :, 1]):.2f} m, depth {scorer_verts[:, :, 2].mean():.2f} m")
        if err.mean() > 0.005:
            raise SystemExit("body check failed: converted parameters do not reproduce CARI4D's body")

    # --- object: CARI4D poses its recentred aligned mesh with pose_abs_postopt (object-to-camera, metres) ---
    T = pr["pose_abs_postopt"].astype(np.float64)
    R, t = T[:, :3, :3], T[:, :3, 3]
    det = np.linalg.det(R)
    if np.abs(det - 1).max() > 1e-3:
        raise SystemExit(f"object rotations are not proper rotations (det range {det.min()}..{det.max()})")
    mesh = trimesh.load(args.aligned_mesh, force="mesh")
    surface = np.asarray(mesh.sample(1000))
    posed = np.einsum("tij,pj->tpi", R, surface) + t[:, None]
    gap = np.array([np.sqrt(((scorer_verts[i, ::4, None] - posed[i, None]) ** 2).sum(-1).min()) for i in range(len(posed))])
    print(f"  body -> object surface gap per frame: min {gap.min() * 100:.1f} cm, median {np.median(gap) * 100:.1f} cm, "
          f"frames within 2 cm: {(gap < 0.02).sum()}/{len(gap)}")
    print(f"  object extents {mesh.extents.round(3)} m, translation range z {t[:, 2].min():.2f}..{t[:, 2].max():.2f} m")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"episode_{args.episode:06d}"
    np.savez(stem.with_suffix(".npz"), pose=pose.astype(np.float64), scales=scales, shape=shape_c,
             object_rotation=R, object_translation=t, object_scale=np.float64(1.0),
             body_check_mean_mm=np.float64(err.mean() * 1000))
    shutil.copyfile(args.aligned_mesh, f"{stem}_object{args.aligned_mesh.suffix}")
    print(f"  wrote {stem}.npz and {stem}_object{args.aligned_mesh.suffix}")


if __name__ == "__main__":
    main()
