"""Re-retarget an episode with a different MANO-to-robot hand scale and register it as a motion variant.

The retargeted Sharpa fingertips stay ~2 cm from the spoon (and 2.5 cm from the pot) while the
human hand touches it; the one episode whose policy manipulates well (38) is at 1.2 cm. A smaller
mano_to_robot_scale (default 1.2) moves the fingertips closer (spoon: left 1.8 -> 1.3 cm at 1.0).
Object poses and meshes are unchanged, so rollouts stay frame-aligned and submittable.

    python scripts/make_retarget_variant.py --split evaluation --episode 35 --scale 1.0 --suffix scale10
    MOTION_SEQ=t3_evaluation_000035_scale10 scripts/train_episode.sh evaluation 35 scale10 ...
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOTION = (ROOT / "motion").resolve()
RG = ROOT.parent / "video_to_data/robotic_grounding"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--split", required=True)
ap.add_argument("--episode", type=int, required=True)
ap.add_argument("--scale", type=float, required=True)
ap.add_argument("--suffix", required=True)
args = ap.parse_args()

seq = f"t3_{args.split}_{args.episode:06d}"
var = f"{seq}_{args.suffix}"
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    shutil.copytree(MOTION / "loaded" / f"sequence_id={seq}", tmp / "in" / f"sequence_id={seq}")
    subprocess.run([str(ROOT / ".venv/bin/python"), "scripts/retarget/ego_recon_to_sharpa.py", "--input_dir", str(tmp / "in"),
                    "--output_dir", str(tmp / "out"), "--save", "--smooth_reference", "--surface_project",
                    "--mano_to_robot_scale", str(args.scale)], cwd=RG, check=True, capture_output=True)
    dst = MOTION / "processed" / f"sequence_id={var}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(tmp / "out" / f"sequence_id={seq}", dst)
stage = MOTION / "reconstructed_stage"
shutil.copy(stage / f"{seq}_support.usda", stage / f"{var}_support.usda")
print(f"wrote {var} (mano_to_robot_scale {args.scale})")
