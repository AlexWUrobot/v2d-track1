"""Batch the V2D Challenge Track 1 reconstruction: third-person RGB video -> CARI4D -> submission NPZ.

Run from reconstruction/ with the host venv active. Two phases:

    # 1. Detect the person and the object on a reference frame of every episode (~10 min) and write
    #    data/track1/detections.json plus a contact sheet to review. Fix bad picks in
    #    data/track1/overrides.json, e.g. {"16": {"object_index": 1}} or {"5": {"ref_frame": 60}},
    #    then re-run detect (cached detections are reused; only overridden picks change).
    python scripts/track1/run_track1_batch.py detect --dataset /path/to/track_1

    # 2. Reconstruct every episode (resumable: finished steps are skipped).
    python scripts/track1/run_track1_batch.py run --dataset /path/to/track_1 [--episodes 3 4 5]

Per episode: SAM2 masks from the detected boxes -> CARI4D mask H5 -> (once per object, on the episode where it
looks largest) MoGe depth + SAM3D mesh, scaled to metric depth and simplified to the 4k-face submission budget ->
CARI4D -> scripts/track1/cari4d_to_v2d_track1.py. Outputs land in data/track1/submission_episodes/, ready for the
submission kit's eval_reconstruction.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from v2d.cari4d.docker.run_inference import run_inference
from v2d.cari4d.docker.run_pack_masks import run_pack_masks
from v2d.grounding_dino.docker.run_image_to_object_bboxes import run_image_to_object_bboxes
from v2d.mesh.docker.run_mesh_align_depth import run_mesh_align_depth
from v2d.mesh.docker.run_mesh_simplify import run_mesh_simplify
from v2d.mesh.docker.run_mesh_transform import run_mesh_transform
from v2d.moge.docker.run_image_to_depth import run_image_to_depth
from v2d.sam2.docker.run_video_to_masks import run_video_to_masks
from v2d.sam3d.docker.run_image_to_mesh import run_image_to_mesh

WORK = Path("data/track1")
WEIGHTS = Path("data/weights")
SUBMISSION = WORK / "submission_episodes"
CANDIDATE_REF_FRAMES = (0, 15, 30, 60, 90, 120, 180, 240)
SUBMISSION_FACE_BUDGET = 4000  # the kit pads/decimates to 4096 faces; track with what gets scored
REFINE_WINDOW = 360  # frames per refinement window; 360 fit in 16 GB with ~6 GB to spare (episode 16)


def load_episodes(dataset: Path) -> list[dict]:
    meta = {d["episode_index"]: d for d in map(json.loads, (dataset / "meta/episodes_metadata.jsonl").open())}
    info = json.loads((dataset / "meta/info.json").read_text())
    episodes = []
    for e in map(json.loads, (dataset / "meta/episodes.jsonl").open()):
        m = meta[e["episode_index"]]
        video = dataset / info["video_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"],
                                                     video_key=m["video_key"], episode_index=e["episode_index"])
        episodes.append({"index": e["episode_index"], "length": e["length"], "object": m["object"],
                         "prompt": m["object_prompt"], "video": video})
    return sorted(episodes, key=lambda e: e["index"])


def ep_dir(ep: dict) -> Path:
    return WORK / f"ep{ep['index']:03d}"


def ep_video(ep: dict) -> Path:
    """CARI4D names the sequence after the video stem: <sequence>.0.color.mp4."""
    path = ep_dir(ep) / f"episode_{ep['index']:06d}.0.color.mp4"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ep["video"], path)
    return path


def extract_frame(video: Path, frame: int, out: Path) -> Path:
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-noautorotate", "-i", str(video),
                        "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", str(out)], check=True)
    return out


def detect_boxes(image: Path, prompt: str, out: Path) -> list[dict]:
    if not out.exists():
        run_image_to_object_bboxes(image_path=str(image), output_path=str(out), prompt=prompt,
                                   model_dir=str(WEIGHTS / "grounding_dino"))
    return sorted(json.loads(out.read_text()), key=lambda d: -d["confidence"])


def box_area(b: dict) -> float:
    return max(0.0, b["x1"] - b["x0"]) * max(0.0, b["y1"] - b["y0"])


# --- phase 1: detect ------------------------------------------------------------------------------


def detect(episodes: list[dict]) -> dict:
    overrides = json.loads((WORK / "overrides.json").read_text()) if (WORK / "overrides.json").exists() else {}
    detections = {}
    for ep in episodes:
        o = overrides.get(str(ep["index"]), {})
        frames = [o["ref_frame"]] if "ref_frame" in o else [f for f in CANDIDATE_REF_FRAMES if f < ep["length"]]
        video = ep_video(ep)
        for frame in frames:
            image = extract_frame(video, frame, ep_dir(ep) / "frames" / f"{frame:06d}.png")
            humans = detect_boxes(image, "person", ep_dir(ep) / f"gdino_human_{frame:06d}.json")
            objects = detect_boxes(image, ep["prompt"], ep_dir(ep) / f"gdino_object_{frame:06d}.json")
            if (humans or "human_box" in o) and (objects or "object_box" in o):
                break
        else:
            print(f"episode {ep['index']}: no frame with both a person and '{ep['object']}' -- set ref_frame or "
                  f"human_box/object_box in overrides.json")
            detections[str(ep["index"])] = None
            continue
        k = int(o.get("object_index", 0))
        human_box = o.get("human_box") or humans[0]["box"]
        object_box = o.get("object_box") or objects[k]["box"]
        detections[str(ep["index"])] = {"ref_frame": frame, "object": ep["object"], "human_box": human_box,
                                        "object_box": object_box, "object_index": -1 if "object_box" in o else k,
                                        "object_candidates": objects, "overridden": bool(o)}
        person = "manual box" if "human_box" in o else "{:.2f}".format(humans[0]["confidence"])
        chosen = "manual box" if "object_box" in o else "#{} of {} ({:.2f})".format(k, len(objects), objects[k]["confidence"])
        print(f"episode {ep['index']:2d}: ref frame {frame}, person {person}, object {chosen}")
    # one mesh per object, from the episode where its box is largest
    sources = {}
    for i, d in detections.items():
        if d and (d["object"] not in sources or box_area(d["object_box"]) > box_area(detections[sources[d["object"]]]["object_box"])):
            sources[d["object"]] = i
    for i, d in detections.items():
        if d:
            d["mesh_source"] = sources[d["object"]] == i
    (WORK / "detections.json").write_text(json.dumps(detections, indent=1))
    contact_sheet(episodes, detections, WORK / "detections_contact_sheet.jpg")
    return detections


def contact_sheet(episodes: list[dict], detections: dict, out: Path, tile=(512, 384), cols=5) -> None:
    rows = -(-len(episodes) // cols)
    sheet = Image.new("RGB", (cols * tile[0], rows * tile[1]), "black")
    for n, ep in enumerate(episodes):
        d = detections.get(str(ep["index"]))
        frame = d["ref_frame"] if d else 0
        img = Image.open(ep_dir(ep) / "frames" / f"{frame:06d}.png").convert("RGB")
        sx, sy = tile[0] / img.width, tile[1] / img.height
        img = img.resize(tile)
        draw = ImageDraw.Draw(img)
        scale = lambda b: (b["x0"] * sx, b["y0"] * sy, b["x1"] * sx, b["y1"] * sy)
        if d:
            for j, c in enumerate(d["object_candidates"]):
                if j != d["object_index"]:
                    draw.rectangle(scale(c["box"]), outline="yellow", width=2)
                    draw.text((c["box"]["x0"] * sx + 3, c["box"]["y0"] * sy + 2), f"#{j}", fill="yellow")
            draw.rectangle(scale(d["human_box"]), outline=(40, 140, 255), width=3)
            draw.rectangle(scale(d["object_box"]), outline="red", width=4)
            draw.text((d["object_box"]["x0"] * sx + 3, d["object_box"]["y0"] * sy + 2), "manual" if d["object_index"] < 0 else f"#{d['object_index']}", fill="red")
        label = f"ep {ep['index']}  f{frame}  {ep['object']}" + ("  [mesh]" if d and d["mesh_source"] else "")
        draw.rectangle((0, 0, tile[0], 18), fill="black")
        draw.text((4, 3), label if d else f"ep {ep['index']}  NO DETECTION", fill="white" if d else "red")
        sheet.paste(img, ((n % cols) * tile[0], (n // cols) * tile[1]))
    sheet.save(out, quality=88)
    print(f"contact sheet: {out}  (blue = person, red = chosen object, yellow = other candidates)")


# --- phase 2: run ---------------------------------------------------------------------------------


def step(log: list, name: str, done: bool, fn) -> None:
    if done:
        return
    start = time.time()
    print(f"    {name} ...", flush=True)
    fn()
    log.append({"step": name, "seconds": round(time.time() - start, 1)})


def object_mesh(ep: dict, d: dict, log: list) -> Path:
    obj_dir = WORK / "objects" / ep["object"]
    final = obj_dir / "object_scaled_4k.glb"
    if final.exists():
        return final
    ref = f"{d['ref_frame']:06d}"
    frame = ep_dir(ep) / "frames" / f"{ref}.png"
    mask = ep_dir(ep) / "sam2_masks" / "1" / f"{ref}.png"
    step(log, "moge_ref_depth", (obj_dir / "depth.png").exists(), lambda: run_image_to_depth(
        image_path=str(frame), depth_path=str(obj_dir / "depth.png"), intrinsics_path=str(obj_dir / "intrinsics.json"),
        weights_path=str(WEIGHTS / "moge")))
    def sam3d() -> None:
        # SAM3D peaks within ~1 GB of a 16 GB GPU; a transient desktop/GPU user can tip it over, so retry once
        for attempt in (1, 2):
            try:
                return run_image_to_mesh(
                    image_path=str(frame), mask_path=str(mask), mesh_path=str(obj_dir / "sam3d.glb"),
                    transform_path=str(obj_dir / "sam3d_transform.json"), intrinsics_path=str(obj_dir / "sam3d_intrinsics.json"),
                    weights_dir=str(WEIGHTS / "sam3d"), with_layout_postprocess=True)
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                print("    sam3d failed; retrying once in 30 s", flush=True)
                (obj_dir / "sam3d.glb").unlink(missing_ok=True)
                time.sleep(30)
    step(log, "sam3d", (obj_dir / "sam3d.glb").exists(), sam3d)
    step(log, "mesh_simplify", (obj_dir / "simplified.glb").exists(), lambda: run_mesh_simplify(
        input_mesh_path=str(obj_dir / "sam3d.glb"), output_mesh_path=str(obj_dir / "simplified.glb"), factor=0.5))
    step(log, "mesh_align_depth", (obj_dir / "scale_transform.json").exists(), lambda: run_mesh_align_depth(
        mesh_path=str(obj_dir / "simplified.glb"), depth_path=str(obj_dir / "depth.png"),
        intrinsics_path=str(obj_dir / "intrinsics.json"), output_transform_path=str(obj_dir / "scale_transform.json"),
        transform_path=str(obj_dir / "sam3d_transform.json")))
    step(log, "mesh_scale", (obj_dir / "object_scaled.glb").exists(), lambda: run_mesh_transform(
        input_mesh_path=str(obj_dir / "simplified.glb"), transform_path=str(obj_dir / "scale_transform.json"),
        output_mesh_path=str(obj_dir / "object_scaled.glb")))
    step(log, "mesh_budget", final.exists(), lambda: run_mesh_simplify(
        input_mesh_path=str(obj_dir / "object_scaled.glb"), output_mesh_path=str(final), face_count=SUBMISSION_FACE_BUDGET))
    return final


def run_episode(ep: dict, d: dict) -> list:
    log = []
    W, seq = ep_dir(ep), f"episode_{ep['index']:06d}"
    video = ep_video(ep)
    prompts = W / "sam2_prompts.json"
    if not prompts.exists():
        prompts.write_text(json.dumps({"prompts": [
            {"frame_index": d["ref_frame"], "object_id": 0, "role": "human", "points": [], "point_labels": [], "box": d["human_box"]},
            {"frame_index": d["ref_frame"], "object_id": 1, "role": "object", "points": [], "point_labels": [], "box": d["object_box"]}]}))
    masks = W / "sam2_masks"
    step(log, "sam2", (masks / "1").exists() and len(list((masks / "1").glob("*.png"))) == ep["length"],
         lambda: run_video_to_masks(video_path=str(video), prompts_path=str(prompts), masks_dir=str(masks),
                                    weights_dir=str(WEIGHTS / "sam2")))
    h5 = W / f"{seq}_masks_k0.h5"
    step(log, "pack_masks", h5.exists(), lambda: run_pack_masks(
        video_path=str(video), human_masks_path=str(masks / "0"), object_masks_path=str(masks / "1"), output_path=str(h5)))
    mesh = WORK / "objects" / ep["object"] / "object_scaled_4k.glb"
    if d["mesh_source"]:
        mesh = object_mesh(ep, d, log)
    elif not mesh.exists():
        raise RuntimeError(f"object mesh for {ep['object']} not built yet (its mesh-source episode failed or has not run)")
    refined = W / "cari4d" / seq / "inference" / "refined.pth"
    step(log, "cari4d", refined.exists(), lambda: run_inference(
        video_path=str(video), mask_h5_path=str(h5), object_mesh_path=str(mesh), weights_path=str(WEIGHTS / "cari4d"),
        output_dir=str(W / "cari4d"), download_models=False, expected_frames=ep["length"],
        # full-clip refinement (batch 0) runs out of 16 GB beyond ~400 frames: optimise contiguous windows instead,
        # with steps scaled so every frame gets about the 300 full-clip updates
        postopt_batch_size=REFINE_WINDOW, postopt_num_steps=max(300, round(300 * ep["length"] / REFINE_WINDOW))))
    out_npz = SUBMISSION / f"{seq}.npz"
    step(log, "convert", out_npz.exists(), lambda: subprocess.run([
        "docker", "run", "--rm", "--runtime=nvidia", "--gpus", "all", "--user", "{}:{}".format(*_ids()), "-e", "HOME=/tmp",
        "-v", f"{Path.cwd()}:/r", "-w", "/r", "v2d_cari4d", "python", "scripts/track1/cari4d_to_v2d_track1.py",
        "--refined", str(refined), "--aligned_mesh", str(W / "cari4d" / seq / "export" / seq / "object_mesh" / "output_aligned.glb"),
        "--mhr_assets", str(WEIGHTS / "cari4d" / "sam3d_body"), "--mhr_model", str(WEIGHTS / "mhr_official" / "mhr_model.pt"), "--episode", str(ep["index"]), "--out_dir", str(SUBMISSION),
        "--video", str(video), "--object_masks", str(masks / "1"), "--preview", str(W / "submission_preview.mp4"),
        "--fp_pkl", str(W / "cari4d" / seq / "foundationpose" / f"{seq}.pkl")],
        check=True))
    return log


def _ids() -> tuple[int, int]:
    import os
    return os.getuid(), os.getgid()


def run(episodes: list[dict], only: list[int] | None) -> None:
    detections = json.loads((WORK / "detections.json").read_text())
    # mesh-source episodes first, so every object has its mesh before its other episodes need it
    todo = [e for e in episodes if only is None or e["index"] in only]
    todo.sort(key=lambda e: (not (detections.get(str(e["index"])) or {}).get("mesh_source", False), e["index"]))
    status_path = WORK / "batch_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for ep in todo:
        d = detections.get(str(ep["index"]))
        if not d:
            print(f"episode {ep['index']}: skipped, no detection")
            continue
        print(f"episode {ep['index']} ({ep['object']}, {ep['length']} frames)", flush=True)
        start = time.time()
        try:
            log = run_episode(ep, d)
            status[str(ep["index"])] = {"ok": True, "minutes": round((time.time() - start) / 60, 1), "steps": log}
        except Exception as error:  # keep going; the failure is recorded and the episode can be re-run alone
            traceback.print_exc()
            status[str(ep["index"])] = {"ok": False, "error": f"{type(error).__name__}: {error}"[:500]}
        status_path.write_text(json.dumps(status, indent=1))
    ok = [i for i, s in status.items() if s["ok"]]
    print(f"done: {len(ok)} episodes ok, failed: {[i for i, s in status.items() if not s['ok']]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["detect", "run"])
    ap.add_argument("--dataset", type=Path, required=True, help="the downloaded track_1 folder")
    ap.add_argument("--episodes", type=int, nargs="*", help="only these episode indexes")
    args = ap.parse_args()
    episodes = load_episodes(args.dataset)
    if args.episodes:
        episodes = [e for e in episodes if e["index"] in args.episodes] if args.phase == "run" else episodes
    detect(episodes) if args.phase == "detect" else run(episodes, args.episodes)


if __name__ == "__main__":
    main()
