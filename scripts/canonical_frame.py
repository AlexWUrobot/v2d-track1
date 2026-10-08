"""Put a reconstructed mesh in the frame convention of the released Track 3 scans.

All ten public scans share one convention (checked in scripts/, see README): the origin is the
surface centroid and the principal axes are the coordinate axes, largest extent on z, middle on
y, smallest on x; along z the third moment is positive (the longer tail points to +z). The x
sign is positive-skew in 8 of 10 scans and is the rule used here; y completes a right-handed frame.

Pose metrics compare our world_T_object against the host's in the scan frame, so an object
without a public scan (wooden_spoon) must be expressed in this frame too.
"""
from __future__ import annotations

import numpy as np
import trimesh


def canonical_transform(mesh: trimesh.Trimesh, samples: int = 50000) -> np.ndarray:
    """canonical_T_mesh (4x4, rigid): maps mesh coordinates into the scan-style frame."""
    pts, _ = trimesh.sample.sample_surface(mesh, samples, seed=0)
    c = mesh.centroid
    p = pts - c
    w, U = np.linalg.eigh(np.cov(p.T))      # ascending variance
    axes = U[:, [0, 1, 2]].T                # rows: x (smallest), y (middle), z (largest)
    for i in (0, 2):
        if np.mean((p @ axes[i]) ** 3) < 0:
            axes[i] = -axes[i]
    axes[1] = np.cross(axes[2], axes[0])
    T = np.eye(4)
    T[:3, :3] = axes
    T[:3, 3] = -axes @ c
    return T


def canonicalize(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray]:
    """(mesh in canonical frame, canonical_T_mesh). Poses convert as w_T_c = w_T_m @ inv(c_T_m)."""
    T = canonical_transform(mesh)
    out = mesh.copy()
    out.apply_transform(T)
    return out, T
