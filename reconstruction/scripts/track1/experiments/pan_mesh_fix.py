"""Shorten a pan mesh's handle and flatten its body, in the mesh's own principal frame (poses stay valid).
SAM 3D built the test black pan (episodes 12-14) from one view with the handle pointing partly at the camera: 61 cm
long with a 33 cm handle and an 11 cm solid wedge body, against a real ~45 cm pan. Kaggle CD-O v42 19.710 ->
v45 19.657 with only the three meshes swapped (no re-track).
    python scripts/track1/experiments/pan_mesh_fix.py <in.glb> <out.glb> [handle_frac 0.75] [height_frac 0.2]
(v2d_cari4d image, for trimesh)"""
import sys
import numpy as np
import trimesh


def pan_mesh_fix(scene, handle_frac=0.75, height_frac=0.2, verbose=True):
    """Handle -> handle_frac x pan diameter, body height -> height_frac x diameter (rim plane kept); in place."""
    geoms = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
    allv = np.concatenate([g.vertices for g in geoms]); c = allv.mean(0)
    _, _, Vt = np.linalg.svd(allv - c, full_matrices=False)
    p = (allv - c) @ Vt.T
    if np.abs(p[:, 0].min()) < np.abs(p[:, 0].max()):          # handle toward -x
        Vt[0] *= -1; p[:, 0] *= -1
    diam = p[:, 1].max() - p[:, 1].min(); r = diam / 2
    root = p[:, 0].max() - 2 * r                                # where the round body ends and the handle starts
    body = p[:, 0] > root
    lo, hi = p[body, 2].min(), p[body, 2].max(); tol = 0.08 * (hi - lo)
    rim = hi if (p[body, 2] > hi - tol).sum() >= (p[body, 2] < lo + tol).sum() else lo   # the flat side is the rim
    old_h, old_t = root - p[:, 0].min(), hi - lo
    if verbose:
        print(f"diameter {diam:.4f}  handle {old_h:.4f} -> {handle_frac * diam:.4f}  "
              f"body height {old_t:.4f} -> {height_frac * diam:.4f}")

    def fix(v):
        q = (v - c) @ Vt.T
        hd = q[:, 0] < root
        q[hd, 0] = root + (q[hd, 0] - root) * (handle_frac * diam / old_h)
        q[~hd, 2] = rim + (q[~hd, 2] - rim) * min(1.0, height_frac * diam / old_t)
        return q @ Vt + c
    for g in geoms:
        g.vertices = fix(np.asarray(g.vertices, float))
    return scene


if __name__ == "__main__":
    scene = trimesh.load(sys.argv[1])
    pan_mesh_fix(scene, *(float(x) for x in sys.argv[3:5]))
    scene.export(sys.argv[2])
