"""Per validation episode, the frames object_scale_check.py would use, with what a second depth model needs to
give its own object-depth ratio: the visible object mask, the person mask, our object's camera-facing median depth
at the tracked pose, and CARI4D's aligned (person-scaled) MoGe medians inside both masks.
    python data/t1val/depth2_prep.py <out dir>      (v2d_cari4d, from reconstruction/)"""
import json, pickle, sys
from pathlib import Path
import cv2, h5py, numpy as np, trimesh
sys.path.insert(0, "/workspace/v2d_cari4d/lib/cari4d")
from prep.mhr_depth_h5 import decode_depth_png_uint16

EPS = {0: "runA", 5: "runA", 7: "runA", 1: "runL", 3: "runL", 4: "runL", 13: "runL", 18: "runL", 22: "runL"}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
summary = {}
for ep, run in EPS.items():
    E = Path(f"data/t1val/{run}/ep{ep:03d}")
    seq = f"episode_{ep:06d}"
    W = E / "cari4d" / seq
    fp = pickle.load(open(W / "foundationpose" / f"{seq}.pkl", "rb"))
    n = len(fp["frames"])
    poses = np.asarray(fp["fp_poses_cam"], np.float64).reshape(n, -1, 4, 4)[:, 0]
    g = lambda k: np.asarray(fp[k], float).reshape(n, -1)[:, 0]
    iou, observed = g("fp_selected_iou"), g("fp_observed_visible_pixels")
    mesh = trimesh.load(W / "export" / seq / "object_mesh" / "output_aligned.glb", force="mesh")
    V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    h5 = h5py.File(W / "depth" / "moge2" / "aligned.h5", "r")
    dep = h5["aligned"][next(iter(h5["aligned"].keys()))]
    good = np.flatnonzero((np.nan_to_num(iou) >= 0.5) & (observed >= 300))
    rows, objs, pers = [], [], []
    for i in good[:: max(1, len(good) // 60)]:
        obj = cv2.imread(str(E / "sam2_masks" / "1" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        person = cv2.imread(str(E / "sam2_masks" / "0" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE) > 0
        ys, xs = np.nonzero(obj)
        if len(xs) == 0 or obj.sum() / ((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) < 0.5:
            continue
        visible = obj & ~person
        d = decode_depth_png_uint16(np.asarray(dep[i])).astype(np.float32) / 1000.0
        if d.shape != visible.shape:
            d = cv2.resize(d, visible.shape[::-1], interpolation=cv2.INTER_NEAREST)
        X, Nc = V @ poses[i, :3, :3].T + poses[i, :3, 3], N @ poses[i, :3, :3].T
        front = (Nc * -X).sum(1) > 0
        ov, pv = d[visible & (d > 0.1)], d[person & (d > 0.1)]
        if len(ov) < 50 or front.sum() < 20 or len(pv) < 500:
            continue
        rows.append({"frame": int(i), "z_ours": float(np.median(X[front, 2])), "moge_obj": float(np.median(ov)),
                     "moge_person": float(np.median(pv))})
        objs.append(visible); pers.append(person)
    np.savez_compressed(out / f"masks_ep{ep:03d}.npz", obj=np.array(objs), person=np.array(pers),
                        frames=np.array([r["frame"] for r in rows]))
    r = np.array([x["moge_obj"] / x["z_ours"] for x in rows])
    summary[ep] = rows
    print(f"ep {ep}: {len(rows)} frames, MoGe ratio median {np.median(r):.3f}", flush=True)
json.dump(summary, open(out / "frames.json", "w"))
