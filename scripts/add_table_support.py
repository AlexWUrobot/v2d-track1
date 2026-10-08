"""Add the round table as a support disk to each episode's support stage.

reconstruct_support_surfaces.py only places disks under objects it sees resting, and writes an
empty stage when it finds none (objects 'always held'), which would drop them to the floor at
reset. The table is always there: its top is the 5th percentile, over frames, of the lowest point
of any object (objects rest on it most of the time and never sink into it), and its radius is the
real table's (~0.6 m diameter in the ego video). Existing disks are kept.

    python scripts/add_table_support.py
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
MOTION = (ROOT / "motion").resolve()
RADIUS = 0.30
THICKNESS = 0.02


def table_top(row: dict) -> tuple[float, np.ndarray]:
    pos = np.array(row["object_body_position"])        # (T, B, 3)
    quat = np.array(row["object_body_wxyz"])           # (T, B, 4)
    lows, xy = [], []
    for b, path in enumerate(row["object_mesh_paths"]):
        v = np.asarray(trimesh.load(path, force="mesh").vertices)
        R = Rotation.from_quat(quat[:, b][:, [1, 2, 3, 0]]).as_matrix()
        z = np.einsum("tij,vj->tvi", R, v)[..., 2] + pos[:, b, 2:3]
        lows.append(z.min(axis=1))
        xy.append(pos[:, b, :2])
    low = np.min(np.stack(lows), axis=0)
    return float(np.percentile(low, 5)), np.concatenate(xy).mean(axis=0)


def main() -> None:
    for parquet in sorted(glob.glob(str(MOTION / "processed/sequence_id=*/robot_name=*/*.parquet"))):
        row = pq.read_table(parquet, columns=["object_body_position", "object_body_wxyz", "object_mesh_paths"]).to_pylist()[0]
        seq = Path(parquet).parent.parent.name.split("=", 1)[1]
        top, center = table_top(row)
        stage = MOTION / "reconstructed_stage" / f"{seq}_support.usda"
        text = stage.read_text()
        text = re.sub(r'\n    def Cylinder "table".*?\n    }\n', "\n", text, flags=re.S)
        disk = f'''    def Cylinder "table" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        uniform token axis = "Z"
        double height = {THICKNESS}
        color3f[] primvars:displayColor = [(0.55, 0.35, 0.2)]
        double radius = {RADIUS}
        double3 xformOp:translate = ({center[0]:.6f}, {center[1]:.6f}, {top - THICKNESS / 2:.6f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
'''
        text = re.sub(r'(def Xform "support_surfaces"\n\{\n)', lambda m: m.group(1) + disk, text, count=1)
        stage.write_text(text)
        print(f"{seq}: table top z={top:.3f} center=({center[0]:.3f},{center[1]:.3f}); "
              f"{text.count('def Cylinder')} disk(s)")


if __name__ == "__main__":
    main()
