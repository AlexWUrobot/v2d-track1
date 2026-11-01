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
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from lib_mhr.mhr_layer import MHRParametricBackend
from lib_mhr.rotations import rot6d_to_rotmat
from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_body

FLIP = (1.0, -1.0, -1.0)
# facebookresearch/MHR v1.0.1 assets/mhr_model.pt, the lod1 model the Track 1 ground truth was generated with
MHR_LOD1_SHA256 = "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc"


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


def smooth_series(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian temporal smoothing along frames (sigma in frames; 0 disables)."""
    return x if sigma <= 0 else gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def smooth_rotations(R: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth [T,3,3] rotations: hemisphere-consistent quaternions, Gaussian filter, renormalise."""
    if sigma <= 0:
        return R
    q = Rotation.from_matrix(R).as_quat()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()


def jitter(x: np.ndarray) -> float:
    """Mean norm of the second frame difference, the quantity ACC-H / ACC-O compare."""
    return float(np.linalg.norm(np.diff(x, 2, axis=0).reshape(len(x) - 2, -1, 3), axis=-1).mean())


def write_preview(video: Path, out: Path, K: np.ndarray, body: np.ndarray, obj: np.ndarray, obj_rgb: np.ndarray,
                  scale: float = 0.5) -> None:
    """Overlay the submitted body (blue points) and object (its own vertex colours), depth-ordered, on the video."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * scale), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
    for i in range(len(body)):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (w, h))
        # body and object drawn together far-to-near, so whichever is nearer the camera covers the other
        points = np.concatenate([body[i], obj[i]])
        colors = np.concatenate([np.tile([255, 140, 40], (len(body[i]), 1)), obj_rgb[:, ::-1]])
        order = np.argsort(-points[:, 2])
        uv = points[order] @ K[i].T
        uv = (uv[:, :2] / uv[:, 2:3] * scale).astype(int)
        for (u, v), color in zip(uv, colors[order]):
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(frame, (int(u), int(v)), 1, tuple(int(x) for x in color), -1)
        cv2.putText(frame, f"frame {i:06d}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def symmetry_rotations(mesh, tol: float = 0.025) -> tuple[np.ndarray, list[np.ndarray]]:
    """Rotations S about the box centre that map the mesh onto itself (always includes identity first).

    Candidates are the 24 proper signed axis permutations in the oriented-bounding-box frame (PCA axes are
    arbitrary for near-isotropic shapes such as a cube). One is kept when the symmetric Chamfer distance
    between uniform surface samples and their rotated copy is below tol * box diagonal.
    """
    from itertools import permutations, product
    from scipy.spatial import cKDTree
    to_box, extents = trimesh.bounds.oriented_bounds(mesh)
    axes, c = to_box[:3, :3], np.linalg.inv(to_box)[:3, 3]
    P = np.asarray(trimesh.sample.sample_surface_even(mesh, 6000, seed=0)[0]) - c
    tree, diagonal = cKDTree(P), np.linalg.norm(extents)
    keep = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            Q = np.zeros((3, 3))
            Q[range(3), perm] = signs
            if np.linalg.det(Q) < 0:
                continue
            S = axes.T @ Q @ axes
            moved = P @ S.T
            if (tree.query(moved)[0].mean() + cKDTree(moved).query(P)[0].mean()) / 2 < tol * diagonal:
                keep.append(S)
    keep.sort(key=lambda S: -np.trace(S))                         # identity first
    return c, keep


COLOUR_DECISIVE_GAIN = 0.15   # colour must beat the unrotated pose by this fraction to override continuity
COLOUR_TIE = 0.05             # candidates within this fraction of the best colour score count as equally good
COLOUR_MIN_POINTS = 200       # visible mesh points (summed over checked frames) a candidate needs to be scored
COLOUR_MIN_SEGMENT = 15       # shorter tracking segments never override continuity on colour


def resolve_symmetry_by_color(mesh, R, t, K, video: Path, masks: Path, frames: list[int],
                              apply: slice = slice(None), previous: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Pick the shape-preserving rotation whose vertex colours best match the video inside the object mask.

    Scores ``frames`` (absolute frame indexes) and applies the winner to frames ``apply`` only, so each
    FoundationPose tracking segment (which can register into a different symmetric pose) is resolved alone.
    """
    import cv2
    V = np.asarray(mesh.vertices, np.float64)
    c, candidates = symmetry_rotations(mesh)
    if len(candidates) == 1:
        return R, t, "no shape symmetry; rotation unchanged"
    colors = np.asarray(mesh.visual.vertex_colors, np.float64)[:, :3]
    normals = np.asarray(mesh.vertex_normals, np.float64)
    cap, images, wanted = cv2.VideoCapture(str(video)), {}, set(frames)
    for i in range(max(frames) + 1):
        ok, img = cap.read()
        if not ok:
            break
        if i in wanted:
            images[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
    scores = []
    for S in candidates:
        Vs, Ns = (V - c) @ S.T + c, normals @ S.T
        err, count = 0.0, 0
        for i, img in images.items():
            mask = cv2.imread(str(masks / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
            X, N = Vs @ R[i].T + t[i], Ns @ R[i].T
            visible = (N * -X).sum(1) > 0                          # faces the camera
            uv = X @ K[i].T
            uv = np.round(uv[:, :2] / uv[:, 2:3]).astype(int)
            h, w = mask.shape
            inside = visible & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            inside[inside] &= mask[uv[inside, 1], uv[inside, 0]] > 0
            if inside.sum() < 50:
                continue
            seen = img[uv[inside, 1], uv[inside, 0]]
            # compare chromaticity so lighting/exposure differences do not dominate
            norm = lambda x: x / (x.sum(1, keepdims=True) + 1e-6)
            err += np.abs(norm(seen) - norm(colors[inside])).sum(1).sum()
            count += inside.sum()
        # no (or too little) visible evidence is not a perfect match: leave the candidate unscored
        scores.append(err / count if count >= COLOUR_MIN_POINTS else np.nan)
    scores = np.asarray(scores, float)
    scored = np.isfinite(scores)
    n_frames = (apply.stop if apply.stop is not None else len(R)) - (apply.start or 0)
    best_score = float(np.nanmin(scores)) if scored.all() else np.nan
    decisive = (scored.all() and n_frames >= COLOUR_MIN_SEGMENT and scores[0] > 0
                and (scores[0] - best_score) / scores[0] >= COLOUR_DECISIVE_GAIN)
    pool = np.flatnonzero(scores <= best_score * (1 + COLOUR_TIE)) if decisive else np.arange(len(candidates))
    # among equally plausible symmetric poses, stay continuous with the previous segment (or turn the least)
    first = apply.start or 0
    angle_to = lambda A, B: np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))
    cost = [angle_to(R[first] @ candidates[i], previous) if previous is not None else angle_to(candidates[i], np.eye(3))
            for i in pool]
    best = int(pool[int(np.argmin(cost))])
    S = candidates[best]
    # point_cam = R (S (p - c) + c) + t  ->  rotation R S, translation R (c - S c) + t
    R_new, t_new = R.copy(), t.copy()
    R_new[apply] = np.einsum("tij,jk->tik", R[apply], S)
    t_new[apply] = t[apply] + np.einsum("tij,j->ti", R[apply], c - S @ c)
    angle = np.degrees(np.arccos(np.clip((np.trace(S) - 1) / 2, -1, 1)))
    why = ("colour-decisive" if decisive else "too little evidence, kept continuity" if not scored.all()
           or n_frames < COLOUR_MIN_SEGMENT else "colour ambiguous, kept continuity")
    return R_new, t_new, (f"{len(candidates)} shape-preserving rotations, colour error {scores[best]:.3f} "
                          f"(identity {scores[0]:.3f}; {why}); applied a {angle:.0f} deg turn")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal [start, end) runs of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def body_object_gap(body: np.ndarray, R: np.ndarray, t: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Per-frame minimum distance between body vertices (already subsampled) and the posed object surface."""
    posed = np.einsum("tij,pj->tpi", R, surface) + t[:, None]
    return np.array([np.sqrt(((body[i][:, None] - posed[i][None]) ** 2).sum(-1).min()) for i in range(len(R))])


def stabilise_object(R: np.ndarray, t: np.ndarray, gap: np.ndarray, visible: np.ndarray | None, *,
                     contact_m: float = 0.05, static_m: float = 0.10, occluded_fraction: float = 0.25,
                     contact_pad: int = 5, min_run: int = 5) -> tuple[np.ndarray, np.ndarray, str]:
    """Physical priors on the tracked object pose, applied before temporal smoothing.

    Occluded frames (visible object pixels below ``occluded_fraction`` of the episode's typical visible area):
    the tracker has no evidence there, so rotation is interpolated between the frames bracketing the occlusion;
    if the object barely moved across it (< ``static_m``), so is translation (a table hidden behind the person
    stays put). Untouched frames (no body vertex within ``contact_m``, padded by ``contact_pad`` frames) whose
    translation stays within ``static_m`` of its median for ``min_run``+ frames: a resting object cannot move, so
    hold the run's mean rotation and median translation.
    """
    from scipy.spatial.transform import Slerp
    R, t = R.copy(), t.copy()
    T = len(R)
    occluded = np.zeros(T, bool)
    if visible is not None and (visible > 0).any():
        occluded = visible < occluded_fraction * np.percentile(visible[visible > 0], 75)
    held_occ = moved_occ = 0
    for a, b in _runs(occluded):
        lo, hi = a - 1, b
        if lo < 0 and hi >= T:
            continue
        if lo < 0 or hi >= T:                       # occluded at the start or end: hold the nearest seen pose
            k = hi if lo < 0 else lo
            R[a:b] = R[k]
            held_occ += b - a
            continue
        frac = (np.arange(a, b) - lo) / (hi - lo)
        R[a:b] = Slerp([0, 1], Rotation.from_matrix(np.stack([R[lo], R[hi]])))(frac).as_matrix()
        if np.linalg.norm(t[hi] - t[lo]) < static_m:
            t[a:b] = t[lo] + frac[:, None] * (t[hi] - t[lo])
            held_occ += b - a
        else:
            moved_occ += b - a
    contact = np.convolve((gap < contact_m).astype(int), np.ones(2 * contact_pad + 1, int), "same") > 0
    held_static = 0
    for a, b in _runs(~contact):
        if b - a < min_run:
            continue
        centre = np.median(t[a:b], 0)
        if np.linalg.norm(t[a:b] - centre, axis=1).max() < static_m:
            R[a:b] = Rotation.from_matrix(R[a:b]).mean().as_matrix()
            t[a:b] = centre
            held_static += b - a
    return R, t, (f"occluded {occluded.sum()} frames ({held_occ} held/interpolated, {moved_occ} rotation-only), "
                  f"untouched-and-static {held_static} frames held still")


def silhouette_iou(points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, mask: np.ndarray,
                   human: np.ndarray | None = None) -> float:
    """IoU of projected surface points (dilated) with the object mask, ignoring pixels the person covers."""
    import cv2
    uv = (points @ R.T + t) @ K.T
    uv = np.round(uv[:, :2] / uv[:, 2:3]).astype(int)
    h, w = mask.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    sil = np.zeros((h, w), np.uint8)
    sil[uv[ok, 1], uv[ok, 0]] = 1
    sil = cv2.dilate(sil, np.ones((5, 5), np.uint8)).astype(bool)
    if human is not None:
        sil &= ~human
    return float((sil & mask).sum() / max((sil | mask).sum(), 1))


FLIP_TASK_WORDS = ("flip", "upside", "turn over", "turn it over")


def restore_resting_side(mesh, R: np.ndarray, t: np.ndarray, gap: np.ndarray, K: np.ndarray, masks: Path,
                         task_text: str, *, contact_m: float = 0.05, contact_pad: int = 5, min_rest: int = 10,
                         upside_down: float = -0.7, silhouette_tolerance: float = 0.95) -> tuple[np.ndarray, np.ndarray, str]:
    """Undo a tracking flip that leaves an object upside down after it is put back down.

    Trackers can follow an object over while it is handled but not back (V2D Track 1 episode 13: a pan tilted for
    wiping ends face down). When the final untouched rest has the object's initial up direction pointing down
    (camera up as gravity), the task does not ask for a flip, and a 180-degree turn about one of the object's box
    axes restores the up direction while fitting the object mask at least ``silhouette_tolerance`` as well, apply
    that turn from the last frame the object went upside down. The image must not contradict it.
    """
    import cv2
    if any(word in task_text.lower() for word in FLIP_TASK_WORDS):
        return R, t, "task asks for a flip; left as tracked"
    T = len(R)
    contact = np.convolve((gap < contact_m).astype(int), np.ones(2 * contact_pad + 1, int), "same") > 0
    runs = _runs(~contact)
    if not runs or runs[-1][1] != T or runs[-1][1] - runs[-1][0] < min_rest:
        return R, t, "no final untouched rest"
    rest = np.arange(*runs[-1])
    up = np.array([0.0, -1.0, 0.0])                          # camera y points down
    u = R[min(3, T - 1)].T @ up                               # object-frame direction that is up at the start
    agree = np.einsum("tij,j->ti", R, u) @ up
    if agree[rest].mean() >= upside_down:
        return R, t, f"rest orientation consistent with the start (up agreement {agree[rest].mean():+.2f})"
    to_box, _ = trimesh.bounds.oriented_bounds(mesh)
    axes, c = to_box[:3, :3], np.linalg.inv(to_box)[:3, 3]
    flips = [axes.T @ np.diag(d) @ axes for d in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1])]
    best = max(flips, key=lambda F: np.mean([(R[i] @ F @ u) @ up for i in rest]))
    points = np.asarray(trimesh.sample.sample_surface_even(mesh, 12000, seed=0)[0])
    pose = lambda i, F: (R[i] @ F, t[i] + R[i] @ (c - F @ c))
    now, flipped = [], []
    for i in rest[:: max(1, len(rest) // 12)]:
        mo = cv2.imread(str(masks / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if mo is None or (mo > 0).sum() < 150:
            continue
        mo = mo > 0
        human_path = masks.parent / "0" / f"{i:06d}.png"
        mh = cv2.imread(str(human_path), cv2.IMREAD_GRAYSCALE) > 0 if human_path.exists() else None
        now.append(silhouette_iou(points, R[i], t[i], K[i], mo, mh))
        flipped.append(silhouette_iou(points, *pose(i, best), K[i], mo, mh))
    if not now:
        return R, t, "upside down at rest but no visible evidence; left as tracked"
    iou_now, iou_flip = float(np.mean(now)), float(np.mean(flipped))
    if iou_flip < silhouette_tolerance * iou_now:
        return R, t, f"upside down at rest but the image prefers it (IoU {iou_now:.2f} vs flipped {iou_flip:.2f}); left as tracked"
    went_down = [i for i in range(1, rest[0] + 1) if agree[i - 1] >= 0 > agree[i]]
    start = went_down[-1] if went_down else rest[0]
    R, t = R.copy(), t.copy()
    for i in range(start, T):
        R[i], t[i] = pose(i, best)
    return R, t, (f"turned upright from frame {start} (up agreement at rest {agree[rest].mean():+.2f}; "
                  f"mask IoU {iou_now:.2f} -> {iou_flip:.2f})")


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
    ap.add_argument("--mhr_model", type=Path, required=True,
                    help="Meta's Apache-2.0 MHR lod1 TorchScript (facebookresearch/MHR v1.0.1 assets/mhr_model.pt), "
                         "as the submission kit requires; not the copy bundled with SAM 3D Body")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--object_rotation", choices=["cari4d", "foundationpose"], default="cari4d",
                    help="CARI4D's refined rotation (default: its object silhouette matches the video as well or better "
                         "on 24 of 30 Track 1 episodes, e.g. iron IoU 0.71 vs 0.66) or FoundationPose's tracked one")
    ap.add_argument("--task_text", default="", help="the episode's task description (from the dataset); a task that asks "
                                                     "for a flip keeps an upside-down final rest as tracked")
    ap.add_argument("--no_stabilise", dest="stabilise", action="store_false",
                    help="skip the occlusion / untouched-object priors (see stabilise_object)")
    ap.add_argument("--human", choices=["refined", "input"], default="refined",
                    help="the body after CoCoNet + contact refinement (default), or the refinement's input body")
    ap.add_argument("--smooth_sigma", type=float, default=2.0, help="temporal Gaussian sigma in frames; 0 disables")
    ap.add_argument("--video", type=Path, help="source video; with --preview writes an overlay of what is submitted")
    ap.add_argument("--object_masks", type=Path, help="SAM2 object mask folder; with --video, resolves rotations of "
                                                        "symmetric objects (e.g. a cube) by matching mesh colours")
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--fp_pkl", type=Path, help="CARI4D foundationpose/<seq>.pkl; symmetry is resolved per tracking "
                                                "segment, split at each (re-)registration")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    d = torch.load(args.refined, map_location="cpu", weights_only=False)
    pr = {k: np.asarray(v) for k, v in d["pr"].items()}
    if args.human == "input":
        pr.update({k: np.asarray(v) for k, v in d["in"].items() if k.startswith("mhr_")})
    frames = [int(m["src_frame"]) for m in d["frame_meta"]]
    if frames != list(range(len(frames))):
        raise SystemExit(f"refined.pth frames are not 0..T-1 video frames: {frames[:5]}...")
    print(f"episode {args.episode}: {len(frames)} frames from {args.refined}")

    import hashlib
    digest = hashlib.sha256(args.mhr_model.read_bytes()).hexdigest()
    if digest != MHR_LOD1_SHA256:
        raise SystemExit(f"{args.mhr_model} is not the MHR lod1 model the Track 1 reference uses (sha256 {digest})")
    backend = MHRParametricBackend(mhr_assets_root=args.mhr_assets, mhr_model_path=args.mhr_model, device=str(device))
    head = backend._ensure_head(device)
    with torch.no_grad():
        model_params, shape = cari4d_model_params(head, pr, device)
        mp = model_params.cpu().double().numpy()
        shape_np = shape.cpu().double().numpy()
        pose = mp[:, :136]
        cari4d_verts = backend.vertices_only({k: torch.as_tensor(v, device=device) for k, v in pr.items()
                                              if k.startswith("mhr_")}).cpu().double().numpy()
        mhr = torch.jit.load(str(args.mhr_model), map_location=device).eval()
        flip = torch.tensor(FLIP, device=device, dtype=torch.float32)

        def decode(pose_: np.ndarray, scales_: np.ndarray, shape_: np.ndarray) -> np.ndarray:
            """The scorer's body: diag(1,-1,-1) @ MHR(shape, [pose, scales], expr=0) / 100, in metres."""
            n = len(pose_)
            full_ = torch.as_tensor(np.concatenate([pose_, np.broadcast_to(scales_, (n, 68))], 1), dtype=torch.float32, device=device)
            sh_ = torch.as_tensor(np.broadcast_to(shape_, (n, 45)).copy(), dtype=torch.float32, device=device)
            out = [mhr(sh_[a:a + 256], full_[a:a + 256], torch.zeros(len(full_[a:a + 256]), 72, device=device), True)[0]
                   for a in range(0, n, 256)]
            return (torch.cat(out) / 100.0 * flip).cpu().double().numpy()

        # --- check 1 (strict): per-frame identities must reproduce CARI4D's own body exactly --------------
        exact = np.linalg.norm(decode(pose, mp[:, 136:], shape_np) - cari4d_verts, axis=-1)
        print(f"  conversion check (per-frame identity, expr=0 vs CARI4D face): mean {exact.mean() * 1000:.2f} mm, "
              f"max {exact.max() * 1000:.2f} mm")
        if exact.mean() > 0.003:
            raise SystemExit("conversion check failed: converted parameters do not reproduce CARI4D's body")

        # --- one identity per episode (Track 1 requires it): best of median, mean and sampled frames --------
        episode_constant(mp[:, 136:], "scales", 1e-5)
        episode_constant(shape_np, "shape", 1e-5)
        sample = np.arange(0, len(pose), max(1, len(pose) // 60))
        candidates = {"median": (np.median(mp[:, 136:], 0), np.median(shape_np, 0)),
                      "mean": (mp[:, 136:].mean(0), shape_np.mean(0))}
        for f in np.linspace(0, len(pose) - 1, 16).astype(int):
            candidates[f"frame {f}"] = (mp[f, 136:], shape_np[f])
        fit = {name: np.linalg.norm(decode(pose[sample], sc, sh) - cari4d_verts[sample], axis=-1).mean()
               for name, (sc, sh) in candidates.items()}
        best = min(fit, key=fit.get)
        scales, shape_c = candidates[best]
        scorer_verts = decode(pose, scales, shape_c)
        err = np.linalg.norm(scorer_verts - cari4d_verts, axis=-1)
        print(f"  episode identity: {best} (median would give {fit['median'] * 1000:.2f} mm); body vs CARI4D "
              f"mean {err.mean() * 1000:.2f} mm, max {err.max() * 1000:.2f} mm, height {np.ptp(scorer_verts[0, :, 1]):.2f} m, "
              f"depth {scorer_verts[:, :, 2].mean():.2f} m")
        if err.mean() > 0.020:
            raise SystemExit("identity check failed: no single body identity fits CARI4D's per-frame bodies within 20 mm")
        if err.mean() > 0.010:
            print("  WARNING identity varies strongly; consider refitting pose with tools/track1/mesh_to_mhr_params.py")

        # --- smoothing: human pose params (angles unwrapped first), then decode what is actually submitted --
        raw_body = scorer_verts
        if args.smooth_sigma > 0:
            unwrapped = pose.copy()
            unwrapped[:, 3:] = np.unwrap(unwrapped[:, 3:], axis=0)
            pose = smooth_series(unwrapped, args.smooth_sigma)
            scorer_verts = decode(pose, scales, shape_c)
        print(f"  human vertex jitter {jitter(raw_body[:, ::10]) * 100:.3f} -> {jitter(scorer_verts[:, ::10]) * 100:.3f} cm/frame^2 "
              f"(sigma {args.smooth_sigma})")

    # --- object: aligned mesh posed object-to-camera in metres -------------------------------------------
    # Rotation from CARI4D's refinement by default (or FoundationPose tracking); translation from contact refinement.
    R_src = pr["pose_abs_postopt"] if args.object_rotation == "cari4d" else np.asarray(d["in"]["pose_abs"])
    R_raw = R_src.astype(np.float64)[:, :3, :3]
    t_raw = pr["pose_abs_postopt"].astype(np.float64)[:, :3, 3]
    det = np.linalg.det(R_raw)
    if np.abs(det - 1).max() > 1e-3:
        raise SystemExit(f"object rotations are not proper rotations (det range {det.min()}..{det.max()})")
    mesh = trimesh.load(args.aligned_mesh, force="mesh")
    if args.video and args.object_masks:
        K_all = np.asarray(d["observations"]["K_full"], np.float64)
        starts = [0]
        if args.fp_pkl and args.fp_pkl.exists():
            import pickle
            source = np.asarray(pickle.load(args.fp_pkl.open("rb"))["fp_emitted_pose_source"]).reshape(len(frames), -1)[:, 0]
            starts = sorted({0, *np.flatnonzero(source == 6).tolist()})   # PoseSource.INITIAL_REGISTRATION
        for a, b in zip(starts, starts[1:] + [len(frames)]):
            n = b - a
            check = sorted(set(range(a, min(b, a + 60), 6)) | set(range(a, b, max(1, n // 20))))
            R_raw, t_raw, note = resolve_symmetry_by_color(mesh, R_raw, t_raw, K_all, args.video, args.object_masks,
                                                           check, apply=slice(a, b), previous=R_raw[a - 1] if a > 0 else None)
            print(f"  symmetry (frames {a}-{b - 1}): {note}")
    surface = np.asarray(mesh.sample(1000))
    if args.object_masks:
        raw_gap = body_object_gap(scorer_verts[:, ::4], R_raw, t_raw, surface)
        R_raw, t_raw, note = restore_resting_side(mesh, R_raw, t_raw, raw_gap, np.asarray(d["observations"]["K_full"], np.float64),
                                                  args.object_masks, args.task_text)
        print(f"  resting side: {note}")
    if args.stabilise:
        visible = None
        if args.fp_pkl and args.fp_pkl.exists():
            import pickle
            visible = np.asarray(pickle.load(args.fp_pkl.open("rb"))["fp_observed_visible_pixels"], float).reshape(len(frames), -1)[:, 0]
        raw_gap = body_object_gap(scorer_verts[:, ::4], R_raw, t_raw, surface)
        R_raw, t_raw, note = stabilise_object(R_raw, t_raw, raw_gap, visible)
        print(f"  stabilise: {note}")
    R, t = smooth_rotations(R_raw, args.smooth_sigma), smooth_series(t_raw, args.smooth_sigma)
    step = lambda Rs: np.degrees(Rotation.from_matrix(np.einsum("tji,tjk->tik", Rs[1:], Rs[:-1])).magnitude()).mean()
    print(f"  object ({args.object_rotation} rotation): rotation change {step(R_raw):.2f} -> {step(R):.2f} deg/frame, "
          f"translation jitter {jitter(t_raw[:, None]) * 100:.3f} -> {jitter(t[:, None]) * 100:.3f} cm/frame^2")
    gap = body_object_gap(scorer_verts[:, ::4], R, t, surface)
    print(f"  body -> object surface gap per frame: min {gap.min() * 100:.1f} cm, median {np.median(gap) * 100:.1f} cm, "
          f"frames within 2 cm: {(gap < 0.02).sum()}/{len(gap)}")
    print(f"  object extents {mesh.extents.round(3)} m, translation range z {t[:, 2].min():.2f}..{t[:, 2].max():.2f} m")
    if args.preview and args.video:
        verts_o = np.asarray(mesh.vertices, np.float64)
        rgb = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(int) if mesh.visual.kind == "vertex" \
            else np.tile([40, 40, 255], (len(verts_o), 1))
        write_preview(args.video, args.preview, np.asarray(d["observations"]["K_full"], np.float64),
                      scorer_verts[:, ::12], np.einsum("tij,pj->tpi", R, verts_o) + t[:, None], rgb)
        print(f"  preview: {args.preview}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"episode_{args.episode:06d}"
    np.savez(stem.with_suffix(".npz"), pose=pose.astype(np.float64), scales=scales, shape=shape_c,
             object_rotation=R, object_translation=t, object_scale=np.float64(1.0),
             body_check_mean_mm=np.float64(err.mean() * 1000))
    shutil.copyfile(args.aligned_mesh, f"{stem}_object{args.aligned_mesh.suffix}")
    print(f"  wrote {stem}.npz and {stem}_object{args.aligned_mesh.suffix}")


if __name__ == "__main__":
    main()
