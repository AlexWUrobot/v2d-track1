"""Batch the V2D Challenge Track 1 reconstruction: third-person RGB video -> CARI4D -> submission NPZ.

Run from reconstruction/ with the host venv active. Two phases:

    # 1. Detect the person and the object on a reference frame of every episode, fully automatically, and write
    #    data/track1/detections.json plus a contact sheet to review (no per-episode manual input).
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
from v2d.grounding_dino.docker.run_image_list_to_object_bboxes import run_image_list_to_object_bboxes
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
OBJECT_BOX_THRESHOLD = 0.2      # low, so the target is among the candidates; the selection below does the rest
PERSON_TRACK_FRAMES = 12        # frames over the episode used to follow the subject
MAX_OBJECT_AREA = 0.2           # a manipulated object never fills a fifth of the frame (curtains, background desks)
REACH_MIN = 0.3                 # the subject's box must cover this much of a candidate on some frame
MOTION_CANDIDATES = 6           # candidates tracked with SAM2 to find the one that moves
MOTION_STRIDE = 3               # track on every 3rd frame at half resolution (fast; motion is all we need)
MOTION_MIN = 0.03               # a candidate "moves" when its mask centre travels 3% of the frame height
MOTION_CLEAR = 0.05             # clear motion: below it the choice is suspect (change fallback); mesh sources need it
CHANGE_THRESHOLD = 40           # per-pixel intensity change (0-255, blurred) counted as "changed"
CHANGE_MIN_AREA = 0.002         # a changed region smaller than 0.2% of the frame is noise
CHANGE_MERGE_GAP = 0.08         # changed regions closer than 8% of the frame width are one object (split by a person)
CHANGE_PIECE_AREA = 0.0002      # smaller pieces (thin legs, edges) may join the largest changed region
SCALE_TOLERANCE = 0.10          # rescale an object mesh when depth says it is >10% off (black pan: 0.65)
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
                         "prompt": m["object_prompt"], "video": video, "task": (e.get("tasks") or [""])[0]})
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


def detect_boxes(image: Path, prompt: str, out: Path, box_threshold: float = 0.35) -> list[dict]:
    if not out.exists():
        run_image_to_object_bboxes(image_path=str(image), output_path=str(out), prompt=prompt,
                                   model_dir=str(WEIGHTS / "grounding_dino"), box_threshold=box_threshold)
    return sorted(json.loads(out.read_text()), key=lambda d: -d.get("confidence", 0.0))


def box_area(b: dict) -> float:
    return max(0.0, b["x1"] - b["x0"]) * max(0.0, b["y1"] - b["y0"])


def box_intersection(a: dict, b: dict) -> float:
    return box_area({"x0": max(a["x0"], b["x0"]), "y0": max(a["y0"], b["y0"]),
                     "x1": min(a["x1"], b["x1"]), "y1": min(a["y1"], b["y1"])})


def box_iou(a: dict, b: dict) -> float:
    inter = box_intersection(a, b)
    return inter / max(box_area(a) + box_area(b) - inter, 1e-9)


def box_gap(a: dict, b: dict) -> float:
    """Distance between two boxes in pixels (0 when they overlap)."""
    dx = max(a["x0"] - b["x1"], b["x0"] - a["x1"], 0.0)
    dy = max(a["y0"] - b["y1"], b["y0"] - a["y1"], 0.0)
    return float(np.hypot(dx, dy))


def person_tracks(ep: dict, video: Path) -> dict[int, list[dict]]:
    """All person boxes on PERSON_TRACK_FRAMES frames spread over the episode (cached)."""
    frames = sorted(set(np.linspace(0, ep["length"] - 1, PERSON_TRACK_FRAMES).astype(int).tolist()))
    folder = ep_dir(ep) / "track_frames"
    for f in frames:
        extract_frame(video, f, folder / f"{f:06d}.png")
    out = ep_dir(ep) / "gdino_person_track.json"
    if not out.exists():
        run_image_list_to_object_bboxes(image_dir=str(folder), output_path=str(out), prompt="person",
                                        model_dir=str(WEIGHTS / "grounding_dino"))
    return {int(stem): [d["box"] for d in boxes] for stem, boxes in json.loads(out.read_text()).items()}


def box_centre(b: dict) -> np.ndarray:
    return np.array([(b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2])


def choose_subject(start_boxes: list[dict], tracks: dict[int, list[dict]], image_height: float) -> tuple[dict, dict[int, dict]]:
    """The person who moves: follow each start box frame to frame (nearest centre) and keep the one with the most
    travel plus apparent height. Bystanders, seated people and a camera operator barely move."""
    best, best_path, best_score = None, {}, -1.0
    for start in start_boxes:
        path, cur, travel = {}, start, 0.0
        for f in sorted(tracks):
            if not tracks[f]:
                continue
            nxt = min(tracks[f], key=lambda b: np.linalg.norm(box_centre(b) - box_centre(cur)))
            travel += np.linalg.norm(box_centre(nxt) - box_centre(cur)) / image_height
            path[f], cur = nxt, nxt
        # travel in image heights, plus apparent height: the subject moves and is usually the nearest person
        score = travel + (start["y1"] - start["y0"]) / image_height
        if score > best_score:
            best, best_path, best_score = start, path, score
    return best, best_path


def crop_detections(image: Path, region: dict, prompts: list[str], out_prefix: Path) -> list[dict]:
    """Run the detector on an enlarged crop of ``region`` so small objects become detectable; boxes in full-frame
    coordinates."""
    img = Image.open(image)
    x0, y0 = max(0, int(region["x0"])), max(0, int(region["y0"]))
    x1, y1 = min(img.width, int(region["x1"])), min(img.height, int(region["y1"]))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return []
    zoom = min(3.0, 1024 / max(x1 - x0, y1 - y0))
    crop_path = out_prefix.with_name(out_prefix.name + "_crop.png")
    if not crop_path.exists():
        img.crop((x0, y0, x1, y1)).resize((round((x1 - x0) * zoom), round((y1 - y0) * zoom))).save(crop_path)
    found = []
    for k, prompt in enumerate(prompts):
        for c in detect_boxes(crop_path, prompt, out_prefix.with_name(f"{out_prefix.name}_crop{k}.json"), OBJECT_BOX_THRESHOLD):
            b = c["box"]
            cw, ch = (x1 - x0) * zoom, (y1 - y0) * zoom
            if b["x0"] <= 2 or b["y0"] <= 2 or b["x1"] >= cw - 2 or b["y1"] >= ch - 2:
                continue   # touches the crop border: likely a truncated object
            found.append({**c, "prompt": prompt, "zoomed": True,
                          "box": {"x0": x0 + b["x0"] / zoom, "y0": y0 + b["y0"] / zoom,
                                  "x1": x0 + b["x1"] / zoom, "y1": y0 + b["y1"] / zoom}})
    return found


def motion_scores(ep: dict, video: Path, frame: int, candidates: list[dict], tag: str) -> list[float]:
    """How far each candidate moves over the episode, as a fraction of the frame height.

    Absolute, not relative to the candidate's size: a box on an object's handle and one on the whole object move
    the same distance (a size-relative score let small part boxes win).

    All candidates are tracked together with SAM2 on a reduced copy of the video (every MOTION_STRIDE-th frame,
    half resolution) starting at ``frame``; the score is the 90th percentile over time of the mask centre's
    distance from where it started. The manipulated object moves; furniture and tripods in the background do not.
    """
    import cv2
    height = None
    folder = ep_dir(ep) / "motion_check" / tag
    small = folder / "reduced.mp4"
    if not small.exists():
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-noautorotate", "-i", str(video), "-vf",
                        f"select=not(mod(n\\,{MOTION_STRIDE})),scale=iw/2:-2", "-vsync", "vfr", str(small)], check=True)
    start = frame // MOTION_STRIDE
    prompts = folder / "prompts.json"
    prompts.write_text(json.dumps({"prompts": [
        {"frame_index": start, "object_id": i, "role": "object", "points": [], "point_labels": [],
         "box": {k: v / 2 for k, v in c["box"].items()}} for i, c in enumerate(candidates)]}))
    masks = folder / "masks"
    if not (masks / str(len(candidates) - 1)).exists():
        run_video_to_masks(video_path=str(small), prompts_path=str(prompts), masks_dir=str(masks),
                           weights_dir=str(WEIGHTS / "sam2"))
    scores = []
    for i, c in enumerate(candidates):
        centres = []
        for f in sorted((masks / str(i)).glob("*.png")):
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0
            height = m.shape[0]
            if m.sum() >= 20:
                ys, xs = np.nonzero(m)
                centres.append((int(f.stem), xs.mean(), ys.mean()))
        if len(centres) < 3:
            scores.append(0.0)
            continue
        centres.sort()
        ref = min(centres, key=lambda c: abs(c[0] - start))
        dist = [np.hypot(x - ref[1], y - ref[2]) / height for _, x, y in centres]
        scores.append(float(np.percentile(dist, 90)))
    return scores


def choose_object(candidates: list[dict], subject: dict, path: dict[int, dict], image_area: float) -> tuple[int, list[dict]]:
    """Index of the object the subject interacts with, and every candidate's score.

    Rejected: boxes larger than MAX_OBJECT_AREA of the frame or that are the subject (IoU > 0.5). A candidate is
    reached when the subject's (slightly enlarged) box covers at least REACH_MIN of it on some tracked frame;
    reached candidates rank by detector confidence + 0.5 * reach (part boxes come with low confidence).
    """
    scored = []
    for c in candidates:
        b = c["box"]
        area = box_area(b)
        if area <= 0 or area > MAX_OBJECT_AREA * image_area or box_iou(b, subject) > 0.5:
            scored.append({**c, "score": -1.0})
            continue
        reach = 0.0
        for s in path.values():
            h = s["y1"] - s["y0"]
            grown = {"x0": s["x0"] - 0.1 * h, "y0": s["y0"], "x1": s["x1"] + 0.1 * h, "y1": s["y1"]}
            reach = max(reach, box_intersection(b, grown) / area)
        reached = reach >= REACH_MIN
        scored.append({**c, "reach": round(reach, 3),
                       "score": round(c.get("confidence", 0.0) + (0.5 * reach + 1.0 if reached else 0.0), 4)})
    best = int(np.argmax([c["score"] for c in scored])) if scored else -1
    return (best if best >= 0 and scored[best]["score"] >= 1.0 else -1), scored


# --- phase 1: detect ------------------------------------------------------------------------------


def change_candidate(ep: dict, video: Path, region: dict) -> dict | None:
    """A candidate box from what changes between the first and last frame, people masked out.

    For objects the detector never proposes (an upside-down desk): the manipulated object ends in a different
    place or pose, the background does not. The largest changed region inside ``region`` (where people go)
    becomes a candidate; the motion check still has to confirm it moves.
    """
    import cv2
    last = ep["length"] - 1
    images, people = [], []
    for f in (0, last):
        path = extract_frame(video, f, ep_dir(ep) / "frames" / f"{f:06d}.png")
        images.append(cv2.GaussianBlur(cv2.imread(str(path)), (9, 9), 0).astype(np.int16))
        people += [d["box"] for d in detect_boxes(path, "person", ep_dir(ep) / f"gdino_human_{f:06d}.json")]
    change = (np.abs(images[0] - images[1]).max(axis=2) > CHANGE_THRESHOLD).astype(np.uint8)
    h, w = change.shape
    for b in people:   # ignore the people, slightly enlarged
        m = 0.1 * (b["y1"] - b["y0"])
        change[max(0, int(b["y0"] - m)):int(b["y1"] + m), max(0, int(b["x0"] - m)):int(b["x1"] + m)] = 0
    keep = np.zeros_like(change)
    keep[max(0, int(region["y0"])):int(region["y1"]), max(0, int(region["x0"])):int(region["x1"])] = 1
    change = cv2.morphologyEx(change & keep, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(change)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < CHANGE_MIN_AREA * h * w:
        return None
    # rejoin pieces of the same object cut apart by a masked-out person: merge nearby changed regions
    to_box = lambda j: {"x0": float(stats[j, 0]), "y0": float(stats[j, 1]),
                        "x1": float(stats[j, 0] + stats[j, 2]), "y1": float(stats[j, 1] + stats[j, 3])}
    box, merged = to_box(k), True
    while merged:
        merged = False
        for j in range(1, n):
            other = to_box(j)
            if stats[j, cv2.CC_STAT_AREA] >= CHANGE_PIECE_AREA * h * w and box_intersection(box, other) < box_area(other) \
                    and box_gap(box, other) < CHANGE_MERGE_GAP * w:
                box = {"x0": min(box["x0"], other["x0"]), "y0": min(box["y0"], other["y0"]),
                       "x1": max(box["x1"], other["x1"]), "y1": max(box["y1"], other["y1"])}
                merged = True
    return {"box": box,
            "confidence": 0.0, "prompt": "change between first and last frame", "change": True}


def detect_on_frame(ep: dict, video: Path, tracks: dict, prompts: list[str], frame: int):
    """Subject + chosen object on one reference frame, or None: (frame, subject, path, best, scored)."""
    image = extract_frame(video, frame, ep_dir(ep) / "frames" / f"{frame:06d}.png")
    humans = detect_boxes(image, "person", ep_dir(ep) / f"gdino_human_{frame:06d}.json")
    if not humans:
        return None
    w, h = Image.open(image).size
    subject, path = choose_subject([d["box"] for d in humans], tracks, h)
    candidates = []
    for k, prompt in enumerate(prompts):
        for c in detect_boxes(image, prompt, ep_dir(ep) / f"gdino_auto_object{k}_{frame:06d}.json", OBJECT_BOX_THRESHOLD):
            candidates.append({**c, "prompt": prompt})
    # zoom into everywhere the subject goes: small objects (an iron on a table) are missed full-frame
    boxes = [subject, *path.values()]
    hmax = max(b["y1"] - b["y0"] for b in boxes)
    region = {"x0": min(b["x0"] for b in boxes) - 0.3 * hmax, "y0": min(b["y0"] for b in boxes),
              "x1": max(b["x1"] for b in boxes) + 0.3 * hmax, "y1": max(b["y1"] for b in boxes)}
    candidates += crop_detections(image, region, prompts, ep_dir(ep) / f"gdino_auto_{frame:06d}")
    unique = []
    for c in sorted(candidates, key=lambda c: -c.get("confidence", 0.0)):
        if all(box_iou(c["box"], u["box"]) < 0.7 for u in unique):
            unique.append(c)
    best, scored = choose_object(unique, subject, path, w * h)
    if best < 0:
        return None
    # among the plausible candidates, the object the person manipulates is the one that moves
    pool = sorted([i for i, c in enumerate(scored) if c["score"] >= 0],
                  key=lambda i: -(scored[i].get("confidence", 0.0) + 0.3 * min(scored[i].get("reach", 0.0), 1.0)))
    pool = pool[:MOTION_CANDIDATES]
    motion = motion_scores(ep, video, frame, [scored[i] for i in pool], f"f{frame:06d}")
    for i, m in zip(pool, motion):
        scored[i]["motion"] = round(m, 3)
    movers = [i for i, m in zip(pool, motion) if m >= MOTION_MIN]
    if movers:   # the most confident detection among the candidates that move (whole object, not a part)
        best = max(movers, key=lambda i: scored[i].get("confidence", 0.0))
    if scored[best].get("motion", 0.0) < MOTION_CLEAR:
        # nothing clearly moves: the target may be something the detector never proposed; try what changed
        # search everywhere any person goes: frame-to-frame linking of the subject can jump to a bystander
        everyone = [b for boxes_t in tracks.values() for b in boxes_t] + [subject]
        hm = max(b["y1"] - b["y0"] for b in everyone)
        people_region = {"x0": min(b["x0"] for b in everyone) - 0.3 * hm, "y0": min(b["y0"] for b in everyone),
                         "x1": max(b["x1"] for b in everyone) + 0.3 * hm, "y1": max(b["y1"] for b in everyone) + 0.1 * hm}
        extra = change_candidate(ep, video, people_region)
        if extra is not None and all(box_iou(extra["box"], c["box"]) < 0.7 for c in scored):
            m = motion_scores(ep, video, frame, [extra], f"f{frame:06d}_change")[0]
            scored.append({**extra, "score": 0.0, "motion": round(m, 3)})
            if m >= MOTION_CLEAR:
                best = len(scored) - 1
    return frame, subject, path, best, scored


def detect(episodes: list[dict], out_name: str = "detections.json") -> dict:
    """Automatic person + object boxes on a reference frame of every episode; no per-episode manual input."""
    detections = {}
    for ep in episodes:
        video = ep_video(ep)
        tracks = person_tracks(ep, video)
        name = ep["object"].replace("_", " ")
        prompts = list(dict.fromkeys([ep["prompt"], name, name.split()[-1]]))   # description, name, category word
        chosen = None
        for frame in [f for f in CANDIDATE_REF_FRAMES if f < ep["length"]]:
            chosen = detect_on_frame(ep, video, tracks, prompts, frame)
            if chosen:
                break
        if chosen is None:
            print(f"episode {ep['index']}: no usable person/object pair on any candidate frame")
            detections[str(ep["index"])] = None
            continue
        frame, subject, path, best, scored = chosen
        detections[str(ep["index"])] = {"ref_frame": frame, "object": ep["object"], "human_box": subject,
                                        "object_box": scored[best]["box"], "object_index": best,
                                        "object_candidates": scored, "subject_path": {str(k): v for k, v in path.items()}}
        c = scored[best]
        print(f"episode {ep['index']:2d}: ref frame {frame}, object #{best} of {len(scored)} (conf {c.get('confidence', 0):.2f}, "
              f"reach {c.get('reach', 0):.2f}, motion {c.get('motion', float('nan')):.2f}"
              f"{', zoomed' if c.get('zoomed') else ''}, '{c['prompt'][:30]}')")
    # one mesh per object, from the episode where its box is largest among those where the chosen object clearly
    # moves (a wrong pick is usually static background), falling back to all episodes of that object
    def clear_mover(d: dict) -> bool:
        return d["object_candidates"][d["object_index"]].get("motion", 0.0) >= MOTION_CLEAR
    sources = {}
    for obj in {d["object"] for d in detections.values() if d}:
        eps = [i for i, d in detections.items() if d and d["object"] == obj]
        pool = [i for i in eps if clear_mover(detections[i])] or eps
        sources[obj] = max(pool, key=lambda i: box_area(detections[i]["object_box"]))
    for i, d in detections.items():
        if d:
            d["mesh_source"] = sources[d["object"]] == i
    (WORK / out_name).write_text(json.dumps(detections, indent=1))
    contact_sheet(episodes, detections, WORK / out_name.replace(".json", "_contact_sheet.jpg"))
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


def check_mesh_scale(ep: dict, mesh: Path, log: list, rerun) -> None:
    """Fix the object mesh's metric scale once, from its mesh-source episode, before other episodes use it.

    scripts/track1/object_scale_check.py compares CARI4D's person-scaled depth with the tracked mesh surface;
    a ratio off by more than SCALE_TOLERANCE rescales the mesh (original kept) and reruns this episode's CARI4D.
    """
    report = mesh.parent / "scale_check.json"
    if report.exists():
        return
    W = ep_dir(ep)
    measured = W / "scale_check_measured.json"
    step(log, "scale_check", measured.exists(), lambda: subprocess.run([
        "docker", "run", "--rm", "--user", "{}:{}".format(*_ids()), "-e", "HOME=/tmp", "-v", f"{Path.cwd()}:/r", "-w", "/r",
        "v2d_cari4d", "python", "scripts/track1/object_scale_check.py", "--episode_dir", str(W), "--out", str(measured)],
        check=True))
    result = json.loads(measured.read_text())
    ratio = result["ratio"]
    applied = ratio is not None and result["frames"] >= 10 and abs(ratio - 1.0) > SCALE_TOLERANCE
    if applied:
        original = mesh.with_name(mesh.stem + "_before_scale_check.glb")
        shutil.copyfile(mesh, original)
        subprocess.run(["docker", "run", "--rm", "--user", "{}:{}".format(*_ids()), "-v", f"{Path.cwd()}:/r", "-w", "/r",
                        "v2d_cari4d", "python", "-c",
                        f"import trimesh; s=trimesh.load('{original}'); s.apply_scale({ratio}); s.export('{mesh}')"],
                       check=True)
        shutil.move(str(W / "cari4d"), str(W / "cari4d_before_scale_check"))
        print(f"    mesh scale off by {ratio:.2f}: rescaled {mesh.parent.name} and rerunning CARI4D", flush=True)
        step(log, "cari4d_rescaled", False, rerun)
    report.write_text(json.dumps({**result, "source_episode": ep["index"], "applied": bool(applied)}, indent=1))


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
    cari4d = lambda: run_inference(
        video_path=str(video), mask_h5_path=str(h5), object_mesh_path=str(mesh), weights_path=str(WEIGHTS / "cari4d"),
        output_dir=str(W / "cari4d"), download_models=False, expected_frames=ep["length"],
        # full-clip refinement (batch 0) runs out of 16 GB beyond ~400 frames: optimise contiguous windows instead,
        # with steps scaled so every frame gets about the 300 full-clip updates
        postopt_batch_size=REFINE_WINDOW, postopt_num_steps=max(300, round(300 * ep["length"] / REFINE_WINDOW)))
    step(log, "cari4d", refined.exists(), cari4d)
    if d["mesh_source"]:
        check_mesh_scale(ep, mesh, log, rerun=cari4d)
    out_npz = SUBMISSION / f"{seq}.npz"
    step(log, "convert", out_npz.exists(), lambda: subprocess.run([
        "docker", "run", "--rm", "--runtime=nvidia", "--gpus", "all", "--user", "{}:{}".format(*_ids()), "-e", "HOME=/tmp",
        "-v", f"{Path.cwd()}:/r", "-w", "/r", "v2d_cari4d", "python", "scripts/track1/cari4d_to_v2d_track1.py",
        "--refined", str(refined), "--aligned_mesh", str(W / "cari4d" / seq / "export" / seq / "object_mesh" / "output_aligned.glb"),
        "--mhr_assets", str(WEIGHTS / "cari4d" / "sam3d_body"), "--mhr_model", str(WEIGHTS / "mhr_official" / "mhr_model.pt"), "--episode", str(ep["index"]), "--out_dir", str(SUBMISSION),
        "--video", str(video), "--object_masks", str(masks / "1"), "--preview", str(W / "submission_preview.mp4"),
        "--fp_pkl", str(W / "cari4d" / seq / "foundationpose" / f"{seq}.pkl"), "--task_text", ep["task"]],
        check=True))
    return log


def _ids() -> tuple[int, int]:
    import os
    return os.getuid(), os.getgid()


def run(episodes: list[dict], only: list[int] | None, detections_name: str = "detections.json") -> None:
    detections = json.loads((WORK / detections_name).read_text())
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
    global WORK, SUBMISSION
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["detect", "run"])
    ap.add_argument("--dataset", type=Path, required=True, help="the downloaded track_1 folder")
    ap.add_argument("--episodes", type=int, nargs="*", help="only these episode indexes")
    ap.add_argument("--detections", default="detections.json", help="detections file written by detect, read by run")
    ap.add_argument("--work", type=Path, default=WORK, help="work folder (e.g. a separate one for validation runs)")
    args = ap.parse_args()
    WORK, SUBMISSION = args.work, args.work / "submission_episodes"
    episodes = load_episodes(args.dataset)
    if args.episodes:   # detect on a subset writes only those episodes: use a separate --detections file
        episodes = [e for e in episodes if e["index"] in args.episodes]
    detect(episodes, args.detections) if args.phase == "detect" else run(episodes, args.episodes, args.detections)


if __name__ == "__main__":
    main()
