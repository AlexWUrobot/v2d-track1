"""Copy an episode's motion with different object masses (e.g. a realistic 50 g spoon).

Every rigid URDF uses a 0.3 kg placeholder mass (as the stock generator does); a wooden spoon
weighs ~50 g. The variant shares meshes and poses with the original and only rewrites the URDF
mass and inertia (scaled by the mass ratio), so its rollouts stay frame-aligned and its meshes are
the same body frames as the original's.

    python scripts/make_mass_variant.py --episode 35 --mass wooden_spoon=0.05 --suffix light50g
    MOTION_SEQ=t3_evaluation_000035_light50g scripts/train_episode.sh evaluation 35 light50g ...
"""
import argparse
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MOTION = (Path(__file__).resolve().parent.parent / "motion").resolve()

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--episode", type=int, required=True)
ap.add_argument("--split", default="evaluation")
ap.add_argument("--mass", action="append", required=True, help="object=kg")
ap.add_argument("--suffix", required=True)
args = ap.parse_args()
masses = dict(m.split("=") for m in args.mass)

seq = f"t3_{args.split}_{args.episode:06d}"
var = f"{seq}_{args.suffix}"
src_assets, dst_assets = MOTION / "merged" / seq / "assets", MOTION / "merged" / var / "assets"
if dst_assets.parent.exists():
    shutil.rmtree(dst_assets.parent)
shutil.copytree(src_assets.parent, dst_assets.parent)
for name, kg in masses.items():
    urdf = dst_assets / f"{name}_rigid.urdf"
    text = urdf.read_text()
    old = float(re.search(r'<mass value="([0-9.eE+-]+)"/>', text).group(1))
    ratio = float(kg) / old
    text = re.sub(r'<mass value="[0-9.eE+-]+"/>', f'<mass value="{float(kg)}"/>', text)
    text = re.sub(r'(i[xyz]{2})="([0-9.eE+-]+)"', lambda m: f'{m.group(1)}="{float(m.group(2)) * ratio:.10f}"', text)
    urdf.write_text(text)
    print(f"{name}: mass {old} -> {kg} kg, inertia x{ratio:.3f}")

src_dir = next((MOTION / "processed" / f"sequence_id={seq}").glob("robot_name=*"))
dst_dir = MOTION / "processed" / f"sequence_id={var}" / src_dir.name
if dst_dir.parent.exists():
    shutil.rmtree(dst_dir.parent)
dst_dir.mkdir(parents=True)
for f in src_dir.glob("*.parquet"):
    table = pq.read_table(f)
    for col in ("object_urdf_paths", "object_mesh_paths"):
        vals = [[p.replace(str(src_assets), str(dst_assets)) for p in row] for row in table.column(col).to_pylist()]
        table = table.set_column(table.schema.get_field_index(col), col, pa.array(vals, type=table.schema.field(col).type))
    pq.write_table(table, dst_dir / f.name)
stage = MOTION / "reconstructed_stage"
shutil.copy(stage / f"{seq}_support.usda", stage / f"{var}_support.usda")
print(f"wrote {var}")
