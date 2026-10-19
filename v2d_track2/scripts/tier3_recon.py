"""Track 2 Tier 3: reconstruct human and object from the 30 exo videos with the Track 1 CARI4D pipeline.

Reuses reconstruction/scripts/track1/run_track1_batch.py (detection, SAM2, mask packing, CARI4D, MHR
conversion) with three changes: the Track 2 dataset layout, its own work folder, and the released metric
object meshes in place of SAM3D meshes (no mesh generation or scale check). Only the videos, meta and
meshes are read; the released trajectories are not.

Run from reconstruction/ with its .venv (Docker images and data/weights in place):

    python ../v2d_track2/scripts/tier3_recon.py detect --dataset <data>/track_2/tier_1_multiview_caption
    python ../v2d_track2/scripts/tier3_recon.py run    --dataset <data>/track_2/tier_1_multiview_caption [--episodes 0 3]

Output: data/track2_tier3/recon_npz/episode_XXXXXX.npz (MHR pose/scales/shape, object R,t; camera frame)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts" / "track1"))
import run_track1_batch as rtb  # noqa: E402
from v2d.mesh.docker.run_mesh_simplify import run_mesh_simplify  # noqa: E402

rtb.WORK = Path("data/track2_tier3")
rtb.SUBMISSION = rtb.WORK / "recon_npz"
MESH_FACES = 4000


def load_episodes(dataset: Path) -> list[dict]:
    info = json.loads((dataset / "meta/info.json").read_text())
    prompts = {o["name"]: o.get("prompt") or o["name"].replace("_", " ") for o in info["objects"]}
    meta = {d["episode_index"]: d for d in map(json.loads, (dataset / "meta/episodes_metadata.jsonl").open())}
    episodes = []
    for e in map(json.loads, (dataset / "meta/episodes.jsonl").open()):
        m = meta[e["episode_index"]]
        video = dataset / info["video_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"],
                                                     video_key="observation.images.exo_camera",
                                                     episode_index=e["episode_index"])
        episodes.append({"index": e["episode_index"], "length": e["length"], "object": m["object"],
                         "prompt": prompts[m["object"]], "video": video, "mesh": dataset / m["mesh"],
                         "task": (e.get("tasks") or [m.get("task", "")])[0]})
    return sorted(episodes, key=lambda e: e["index"])


def released_mesh(ep: dict) -> Path:
    """The released metric mesh, decimated to the face budget CARI4D was run with in Track 1."""
    out = rtb.WORK / "objects" / ep["object"] / "object_scaled_4k.glb"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        run_mesh_simplify(input_mesh_path=str(ep["mesh"]), output_mesh_path=str(out), face_count=MESH_FACES)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["detect", "run"])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--episodes", type=int, nargs="*")
    args = ap.parse_args()
    episodes = load_episodes(args.dataset)
    if args.episodes:
        episodes = [e for e in episodes if e["index"] in args.episodes]
    rtb.WORK.mkdir(parents=True, exist_ok=True)
    if args.phase == "detect":
        rtb.detect(episodes, "detections.json" if not args.episodes else "detections_subset.json")
        return
    detections = {}
    for name in ("detections.json", "detections_subset.json"):
        if (rtb.WORK / name).exists():
            detections.update(json.loads((rtb.WORK / name).read_text()))
    for ep in episodes:
        released_mesh(ep)
        d = detections.get(str(ep["index"]))
        if d:
            detections[str(ep["index"])] = {**d, "mesh_source": False}
    (rtb.WORK / "detections_run.json").write_text(json.dumps(detections, indent=1))
    rtb.run(episodes, args.episodes, "detections_run.json")


if __name__ == "__main__":
    main()
