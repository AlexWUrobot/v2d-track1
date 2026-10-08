"""Metric depth from the ego mono stereo pair (ego_cam_c left, ego_cam_b right, 75 mm baseline).

The released clips are upright, but this pair rectifies best with the calibration as given
(not mirrored for the 180-degree mount); a small residual vertical misalignment remains, stable
over time, and is removed with an affine row correction fitted to SIFT matches.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALIB = ROOT / "data/public/meta/camera_calibration.json"
SIZE = (1280, 800)


@dataclass
class StereoRig:
    map_l: tuple
    map_r: tuple
    R1: np.ndarray        # rect_left_T_cam_c rotation
    P1: np.ndarray
    f: float
    baseline: float
    dy_coef: np.ndarray   # dy(x, y) = a + b x + c y, left minus right, rectified pixels

    @staticmethod
    def load() -> "StereoRig":
        cal = json.loads(CALIB.read_text())
        cams = cal["cameras"]
        pair = next(p for p in cal["stereo_pairs"] if p["camera"] == "ego")
        E = np.array(pair["left_to_right"], dtype=float)
        K = lambda n: (np.array(cams[n]["intrinsic_matrix"], float), np.array(cams[n]["distortion_coefficients"], float))
        Kl, Dl = K(pair["left"])
        Kr, Dr = K(pair["right"])
        R1, R2, P1, P2, *_ = cv2.stereoRectify(Kl, Dl, Kr, Dr, SIZE, E[:3, :3].copy(), E[:3, 3].reshape(3, 1).copy(), alpha=0)
        return StereoRig(
            cv2.initUndistortRectifyMap(Kl, Dl, R1, P1, SIZE, cv2.CV_32FC1),
            cv2.initUndistortRectifyMap(Kr, Dr, R2, P2, SIZE, cv2.CV_32FC1),
            R1, P1, float(P1[0, 0]), float(-P2[0, 3] / P2[0, 0]), np.zeros(3),
        )

    def rectify(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = cv2.remap(left, *self.map_l, cv2.INTER_LINEAR)
        mx, my = self.map_r
        if self.dy_coef.any():
            ys, xs = np.mgrid[0:SIZE[1], 0:SIZE[0]].astype(np.float32)
            dy = (self.dy_coef[0] + self.dy_coef[1] * xs + self.dy_coef[2] * ys).astype(np.float32)
            # Sample the right image at y - dy so its rows line up with the left image.
            mx = cv2.remap(mx, xs, ys - dy, cv2.INTER_LINEAR)
            my = cv2.remap(my, xs, ys - dy, cv2.INTER_LINEAR)
        b = cv2.remap(right, mx, my, cv2.INTER_LINEAR)
        return a, b

    def fit_row_correction(self, pairs: list[tuple[np.ndarray, np.ndarray]]) -> None:
        self.dy_coef = np.zeros(3)
        sift = cv2.SIFT_create(4000)
        rows, dys = [], []
        for left, right in pairs:
            a, b = self.rectify(left, right)
            k1, d1 = sift.detectAndCompute(a, None)
            k2, d2 = sift.detectAndCompute(b, None)
            for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2):
                if m.distance < 0.7 * n.distance:
                    (x1, y1), (_, y2) = k1[m.queryIdx].pt, k2[m.trainIdx].pt
                    if abs(y1 - y2) < 8:
                        rows.append((1.0, x1, y1))
                        dys.append(y1 - y2)
        A, d = np.array(rows), np.array(dys)
        coef = np.linalg.lstsq(A, d, rcond=None)[0]
        keep = np.abs(d - A @ coef) < 1.5
        self.dy_coef = np.linalg.lstsq(A[keep], d[keep], rcond=None)[0]

    def disparity(self, a: np.ndarray, b: np.ndarray, max_disp: int = 160) -> np.ndarray:
        """Rectified grey pair -> left disparity in pixels (NaN where invalid)."""
        sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=max_disp, blockSize=5, P1=8 * 25, P2=32 * 25,
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        d = sgbm.compute(a, b).astype(np.float32) / 16.0
        d[d <= 0.5] = np.nan
        return d

    def depth(self, disp: np.ndarray) -> np.ndarray:
        return self.f * self.baseline / disp
