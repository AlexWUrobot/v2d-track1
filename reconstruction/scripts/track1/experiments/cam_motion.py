"""Does the camera move? Phase-correlation shift of each frame against the first (grayscale, downsampled), per episode."""
import sys, glob
import cv2, numpy as np
for path in sys.argv[1:]:
    cap = cv2.VideoCapture(path); ref = None; shifts = []; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % 30 == 0:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25).astype(np.float32)
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            if ref is None: ref = g
            (dx, dy), resp = cv2.phaseCorrelate(ref, g, win)
            shifts.append((i, 4 * dx, 4 * dy, resp))
        i += 1
    s = np.array(shifts)
    print(f"{path.split('/')[-1]}: {i} frames, max |shift| {np.abs(s[:, 1:3]).max():.1f} px, median {np.median(np.hypot(s[:,1], s[:,2])):.1f} px")
