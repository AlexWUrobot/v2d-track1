#!/usr/bin/env python3
"""Control rate giving exactly one reference sample per source video frame at a playback speed.

FlashCHORD's loader samples int((T-1)/src_fps * control_fps / speed) points evenly over the clip
(flash_chord/data/resampling.py). control = src_fps * speed * (T + 0.5) / (T - 1) makes that exactly
T, so sample k falls on source frame k and the evaluator's reference_frame matches the scoring roster.

    scripts/playback_fps.py 373 0.5   ->  10.167894855622322
"""
import sys

SRC_FPS = 20.254119873046875  # Track 3 fps as stored (float32) in the motion parquet
T, speed = int(sys.argv[1]), float(sys.argv[2])
fps = SRC_FPS if speed == 1.0 else SRC_FPS * speed * (T + 0.5) / (T - 1)
assert int((T - 1) / SRC_FPS * fps / speed) == T or speed == 1.0
print(repr(fps))
