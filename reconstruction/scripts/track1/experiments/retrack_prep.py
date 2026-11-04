"""Set up a CARI4D re-track with each episode's object mesh scaled by s = ratio ** power (ratio from
object_camera_scale's camera_scale.json, measured on the final run). The new work folder hard-links the source
run's inputs and the stages that do not depend on the mesh (01 depth .. 04 depth alignment); the scaled
output_aligned.glb replaces the export's mesh, so run_track1_batch.py reruns only 05 FoundationPose ..
08 render and the convert step:
    python scripts/track1/experiments/retrack_prep.py --src data/t1val/runL --dst data/t1val/rt_r1 \
        --scales data/t1val/variants/all_cs/camera_scale.json --power 1 --episodes 3 4 13 18
    python scripts/track1/run_track1_batch.py run --dataset data/t1val/dataset --work data/t1val/rt_r1 --episodes 3 4 13 18
(prep runs in v2d_cari4d, from reconstruction/, for trimesh)"""
import argparse, json, os, shutil
from pathlib import Path
import trimesh
from pan_mesh_fix import pan_mesh_fix

ap = argparse.ArgumentParser()
ap.add_argument("--src", type=Path, required=True)
ap.add_argument("--dst", type=Path, required=True)
ap.add_argument("--scales", type=Path, help="camera_scale.json; omit to keep the mesh size")
ap.add_argument("--pan-fix", action="store_true", help="also shorten the handle / flatten the body (pan_mesh_fix.py)")
ap.add_argument("--power", type=float, default=1.0)
ap.add_argument("--episodes", type=int, nargs="+", required=True)
args = ap.parse_args()
scales = json.load(open(args.scales))["episodes"] if args.scales else {}
args.dst.mkdir(parents=True, exist_ok=True)
for name in ("detections.json",):
    shutil.copyfile(args.src / name, args.dst / name)
if not (args.dst / "objects").exists():
    shutil.copytree(args.src / "objects", args.dst / "objects", copy_function=os.link)
CONTAINER = Path("/data/video_path/cari4d")           # how run_inference mounts the episode folder
for ep in args.episodes:
    e = scales.get(str(ep), {"ratio": None, "frames": 0})
    s = e["ratio"] ** args.power if e["ratio"] is not None and e["frames"] >= 10 else 1.0
    src, dst, seq = args.src / f"ep{ep:03d}", args.dst / f"ep{ep:03d}", f"episode_{ep:06d}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link, ignore=shutil.ignore_patterns(
        "cari4d_before_scale_check", "submission_preview.mp4", "foundationpose", "inference", "pipeline_report.json"))
    W = dst / "cari4d" / seq
    for stage in ("05_object_pose", "06_coconet", "07_refinement", "08_render"):
        (W / ".stages" / f"{stage}.json").unlink(missing_ok=True)   # absent if the stage never ran
    mesh_path = W / "export" / seq / "object_mesh" / "output_aligned.glb"
    scene = trimesh.load(mesh_path, force="scene", process=False)
    scene.apply_scale(s)                               # the aligned mesh is centred on its oriented-bounds origin
    if args.pan_fix:
        pan_mesh_fix(scene)
    mesh_path.unlink()                                  # break the hard link before writing
    mesh_path.write_bytes(scene.export(file_type="glb"))
    marker_path = W / ".stages" / "02_export.json"
    marker = json.loads(marker_path.read_text())
    marker_path.unlink()
    st = mesh_path.stat()
    for o in marker["outputs"]:
        if o["path"].endswith("output_aligned.glb"):
            o.update(size=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    marker_path.write_text(json.dumps(marker))
    print(f"ep {ep}: mesh scale {s:.4f} (ratio {e['ratio']}, {e['frames']} frames)", flush=True)
