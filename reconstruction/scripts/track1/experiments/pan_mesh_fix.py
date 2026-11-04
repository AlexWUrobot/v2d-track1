"""Shorten a pan mesh's handle and flatten its body, in the mesh's own principal frame (poses stay valid).
    python pan_fix.py <in.glb> <out.glb> [handle_frac 0.75] [height_frac 0.2]"""
import sys, numpy as np, trimesh
src, dst = sys.argv[1], sys.argv[2]
hf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.75
tf = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
scene = trimesh.load(src)
geoms = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
allv = np.concatenate([g.vertices for g in geoms]); c = allv.mean(0)
_, _, Vt = np.linalg.svd(allv - c, full_matrices=False)
p = (allv - c) @ Vt.T
if np.abs(p[:, 0].min()) < np.abs(p[:, 0].max()): Vt[0] *= -1; p[:, 0] *= -1     # handle toward -x
diam = p[:, 1].max() - p[:, 1].min(); r = diam / 2
centre = p[:, 0].max() - r; root = centre - r
body = p[:, 0] > root
lo, hi = p[body, 2].min(), p[body, 2].max(); tol = 0.08 * (hi - lo)
rim = hi if (p[body, 2] > hi - tol).sum() >= (p[body, 2] < lo + tol).sum() else lo
old_h, old_t = root - p[:, 0].min(), hi - lo
print(f"diameter {diam:.4f}  handle {old_h:.4f} -> {hf * diam:.4f}  body height {old_t:.4f} -> {tf * diam:.4f}  (rim side {'hi' if rim == hi else 'lo'})")
def fix(v):
    q = (v - c) @ Vt.T
    hd = q[:, 0] < root
    q[hd, 0] = root + (q[hd, 0] - root) * (hf * diam / old_h)
    bd = ~hd
    q[bd, 2] = rim + (q[bd, 2] - rim) * min(1.0, tf * diam / old_t)
    return q @ Vt + c
for g in geoms: g.vertices = fix(np.asarray(g.vertices, float))
scene.export(dst)
