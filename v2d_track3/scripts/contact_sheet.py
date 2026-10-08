"""Contact sheet of an episode's ego_cam_a video (12 evenly spaced frames, labelled) for picking REF.

    python scripts/contact_sheet.py --split evaluation --episode 1 --out sheet.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--episode", type=int, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--n", type=int, default=12)
args = ap.parse_args()
video = ROOT / "data" / args.split / "videos/chunk-000/observation.images.ego_cam_a" / f"episode_{args.episode:06d}.mp4"
cap = cv2.VideoCapture(str(video))
T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
tiles = []
for t in np.linspace(0, T - 1, args.n).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
    ok, f = cap.read()
    f = cv2.resize(f, (338, 253))
    cv2.putText(f, str(t), (8, 34), 0, 1.1, (0, 255, 255), 3)
    tiles.append(f)
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(str(args.out), np.vstack(rows))
print(f"{video.name}: {T} frames")
