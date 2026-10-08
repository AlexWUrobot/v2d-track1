# V2D Challenge — Track 3 (Egocentric)

Pipeline: ego_cam_a video → undistort with factory calibration → HaMeR hands + FoundationPose
objects (scanned meshes) + DROID-SLAM → floating Sharpa retarget → FlashCHORD policy per episode →
evaluate → pack/submit (poses CSV + meshes Parquet).

`data` links to the Track 3 release; `recon/`, `motion/`, `outputs/`, `results/`, `logs/`, `dev/`
are symlinks into `/data/v2d_track3`.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python opencv-python-headless pyarrow pandas trimesh numpy scipy pillow
```

Reconstruction runs from `../video_to_data/reconstruction` with its `.venv` (host wrappers from
`scripts/install_ego_reconstruction_packages.sh`). The ego images are ported to Blackwell
(sm_120, pytorch 2.7.1-cuda12.8). FoundationPose uses the `nvlabs_pytorch` backend, because
TensorRT 10.7 has no sm_120 support (`V2D_FOUNDATION_POSE_BACKEND`).

HaMeR needs `MANO_RIGHT.pkl` from https://mano.is.tue.mpg.de/ (registration), placed under
`../video_to_data/reconstruction/data/weights/hamer/data/mano/`. Retargeting needs `MANO_LEFT.pkl` too.

## 1. Prepare and reconstruct an episode

```bash
.venv/bin/python scripts/prep_episode.py --split public --episode 0   # undistort + mesh OBJs
scripts/recon_episode.sh public 0                                     # one pipeline run per object
```

`prep_episode.py` writes `recon/<split>/episode_XXXXXX/shared/anycalib/` (undistorted video and
true intrinsics in the pipeline's AnyCalib cache slots) and `episode.json`. The ego device is
mounted upside down and the clips are released upright, so the calibration is mirrored:
principal point → (W-1-cx, H-1-cy), odd distortion terms negated.

## 2. Score against public ground truth

```bash
.venv/bin/python scripts/score_episode.py --episode 0 --traj <traj.npz>
```

This uses the kit's metric functions, including the initial-pose alignment. AUC uses the public scan's
surface samples, not the host's embedded vertices.

Floor to beat: holding every object at its true frame-0 pose scores, on the 20 public episodes,
mean AUC 0.445, SP-SR 0.45, MP-SR 0, RPE 10.9 cm, MPPE 9.3 cm.
