"""Does GVHMR (a video body model) track the torso better than our per-frame MHR body? The kit's 22 MHR body joints
follow SMPL's order, so they pair with GVHMR's SMPL-X joints 0..21.
(1) per-frame torso orientation error against the truth, as spread around the clip mean (what the first-frame Sim3
    cannot absorb), for ours and for GVHMR;
(2) CD-H / CD-O when our body is moved rigidly each frame so its torso follows GVHMR's (after removing the one
    rigid offset between the two models over the clip, and GVHMR's depth scaled to ours).
    python data/t1val/gvhmr_transfer.py <pred dir> <gvhmr dir> <episode> [<episode> ...]   (v2d_cari4d, GPU)"""
import sys
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, "scripts/track1")
import tier1_validation as tv

pred, gdir, eps = Path(sys.argv[1]), Path(sys.argv[2]), [int(e) for e in sys.argv[3:]]
dev = "cuda"
ms, bm = tv.kit_modules(Path("/k"))
body = tv.TorchMHR(Path("data/weights/mhr_official/mhr_model.pt"), device=dev)
JIDX = list(ms.MHR_TABLE3_BODY_JOINT_INDICES)
TORSO = [0, 1, 2, 3, 6, 9, 12, 13, 14, 16, 17]   # pelvis, hips, spine 1-3, neck, collars, shoulders
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)


def kabsch(src, dst):
    """Per batch item rigid fit dst ~ src @ R + t (no scale)."""
    ms_, md = src.mean(1, keepdim=True), dst.mean(1, keepdim=True)
    u, _, vh = torch.linalg.svd((src - ms_).transpose(1, 2) @ (dst - md))
    corr = torch.ones(len(src), 3, dtype=src.dtype, device=src.device)
    corr[:, -1] = torch.sign(torch.linalg.det(u @ vh))
    R = (u * corr[:, None]) @ vh
    return R, md[:, 0] - (ms_[:, 0, None] @ R)[:, 0]


def angle(Ra, Rb):
    c = ((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def mean_rot(R):
    u, _, vh = torch.linalg.svd(R.sum(0))
    D = torch.eye(3, dtype=R.dtype, device=R.device)
    D[2, 2] = torch.sign(torch.linalg.det(u @ vh))
    return u @ D @ vh


def spread(Rs):
    return angle(Rs, mean_rot(Rs).expand_as(Rs))


rows = {}
for ep in eps:
    g = Path(f"data/t1val/gt/episode_{ep:06d}.npz")
    fr = np.load(g)["scored_frames"]
    tgt, _ = tv.episode_arrays(ms, bm, body, g, fr, ep)
    prd, _ = tv.episode_arrays(ms, bm, body, pred / f"episode_{ep:06d}.npz", fr, ep)
    d = np.load(pred / f"episode_{ep:06d}.npz")
    pose = gaussian_filter1d(np.unwrap(np.asarray(d["pose"], float), axis=0), 4, axis=0, mode="nearest")
    verts, joints = body(np.concatenate([pose[fr], np.broadcast_to(d["scales"], (len(fr), 68))], 1), d["shape"])
    al, bd = body.roles["alignment"], body.roles["body"]
    V, J = T(verts), T(joints[:, JIDX])
    gv = np.load(gdir / f"gvhmr_ep{ep:03d}.npz")
    G = T(gv["joints"][fr])
    Jg = T(tgt["mhr_joints"])
    Ag, Hg, Op, Og = T(tgt["mhr_vertices"]), T(tgt["human_surface_points"]), T(prd["object_surface_points"]), T(tgt["object_surface_points"])
    cJ, cG = J[:, TORSO].mean(1), G[:, TORSO].mean(1)
    k = (cJ.norm(dim=-1) / cG.norm(dim=-1)).median().item()
    Gs = G * k
    # (1) torso orientation error spread vs truth
    Rour, _ = kabsch(J[:, TORSO], Jg[:, TORSO])
    Rgv, _ = kabsch(Gs[:, TORSO], Jg[:, TORSO])
    print(f"ep {ep:2d}: centroid ours {cJ.mean(0).cpu().numpy().round(2)} gvhmr {cG.mean(0).cpu().numpy().round(2)} depth scale k {k:.3f}"
          f" | torso orient. spread vs truth: ours {spread(Rour).mean():.2f} deg, gvhmr {spread(Rgv).mean():.2f} deg", flush=True)
    # (2) per-frame rigid map ours -> GVHMR torso, minus the one clip-wide map
    Rt, tt = kabsch(J[:, TORSO], Gs[:, TORSO])
    Rb, tb = kabsch(J[:, TORSO].reshape(1, -1, 3), Gs[:, TORSO].reshape(1, -1, 3))
    Rc = Rt @ Rb[0].T                                    # X -> ((X @ Rt + tt) - tb) @ Rb^T
    tc = (tt - tb) @ Rb[0].T
    ray = cJ / cJ.norm(dim=-1, keepdim=True)

    def moved(X, part):
        if part.startswith("rot") and part[3:].isdigit():  # a fraction of the rotation, about our torso centre
            from scipy.spatial.transform import Rotation
            w = int(part[3:]) / 100
            Rw = T(Rotation.from_rotvec(Rotation.from_matrix(Rc.cpu().numpy()).as_rotvec() * w).as_matrix())
            return (X - cJ[:, None]) @ Rw + cJ[:, None]
        if part == "rot":                                # rotate about our torso centre only
            return (X - cJ[:, None]) @ Rc + cJ[:, None]
        Y = X @ Rc + tc[:, None]
        if part == "rot+side":                           # keep our depth along the ray
            c2 = cJ[:, None] @ Rc + tc[:, None]
            Y = Y - ((c2[:, 0] - cJ) * ray).sum(-1)[:, None, None] * ray[:, None]
        return Y

    n = len(fr)
    for name, part, obj in (("ours", None, False), ("rot15", "rot15", False), ("rot25", "rot25", False),
                            ("rot40", "rot40", False), ("rot", "rot", False), ("rot+trans", "full", False),
                            ("rot+side", "rot+side", False), ("rot+trans,obj", "full", True),
                            ("rot+side,obj", "rot+side", True)):
        Vn = V if part is None else moved(V, part)
        On = moved(Op, part) if obj else Op
        s0, R0, t0 = tv.sim3_batch(Vn[:1, al], Ag[:1])
        a = lambda X: tv.sim3_apply(X, s0.expand(len(X)), R0.expand(len(X), 3, 3), t0.expand(len(X), 3))
        h = tv.chamfer_series(a(Vn[:, bd]), Hg).mean().item() * 100
        o = tv.chamfer_series(a(On), Og).mean().item() * 100
        rows.setdefault(name, []).append((h, o))
        print(f"   {name:14s} CD-H {h:6.2f}  CD-O {o:6.2f}", flush=True)
for name, v in rows.items():
    v = np.array(v)
    print(f"MEAN {name:14s} CD-H {v[:, 0].mean():6.3f}  CD-O {v[:, 1].mean():6.3f}")
