# Open4D — V2D Challenge Track 2 submission container

Team: Open4D. Code: https://github.com/AlexWUrobot/v2d-track1 at commit
c9b2560821baa495ced6365b3ae6216897dd0bb9 (all three tiers), checked out in `code/`.

| Label | Kaggle file | Submission IDs (AUC, SP-SR, MP-SR, MPPE) |
|---|---|---|
| tier1 | submitted/track2_tier1_results_select_1029_0530.csv | 57770876, 57770878, 57770881, 57770883 |
| tier2 | submitted/track2_tier2_results_select_1029_0505.csv | 57770199, 57770202, 57770205, 57770206 |
| tier3 | submitted/track2_tier3_mix_grasp.csv | 57686552, 57686553, 57686555, 57686559 |

## Layout

- `weights/<tier>/episode_XXXXXX.safetensors`: the exact policy evaluated for each episode
  (SHA-256 equals the file's `checkpoint_sha256`).
- `outputs/<tier>/rollouts/`: the evaluator outputs packed into each submitted file.
- `frame_references/tier3/`: the Tier 3 reconstruction passed to the packer with `--frame-references`.
- `kit/`: the submission kit that packed and uploaded the files; `verifier_kit/`: the current kit.
- `code/robotic_grounding/flash_chord/.venv`: the FlashCHORD runtime the policies were evaluated
  with (uv virtualenv, Python 3.11, pip CUDA 13 and cuDNN wheels). It was evaluated on the host,
  not in a Docker image, so this image reproduces that host layout:
  - `/home/lifan/Documents/GitHub/v2d/v2d-track1` links to `/submission/code`, and the uv Python
    interpreter is at its original path.
  - Each checkpoint stores the absolute path of its training input (retargeted G1 motion parquet,
    object mesh and support stage). Policies were trained on two PCs, so these inputs are under
    `code/v2d_track2/work/` (paths starting with `/home/lifan`) and under
    `/home/sean/Documents/GitHub/v2d/v2d-track1/v2d_track2/work/` (paths starting with `/home/sean`).

## Requirements and run time

- One NVIDIA GPU with at least 12 GB of memory, and a driver that supports CUDA 13 (R580 or newer).
  Developed on an RTX 5070 (12 GB).
- About 1–2 minutes per episode, so about 1–1.5 hours per tier for 30 episodes; use `--parallel 2`
  or more on a larger GPU.
- The challenge dataset mounted read-only at `/data` (Track 2 files only; the videos are not needed).

## Commands

```bash
docker run --rm --network none -v DATASET:/data:ro open4d-v2d-submission:final \
    /submission/run.sh verify --dataset-root /data
docker run --rm --gpus all --network none -v DATASET:/data:ro -v "$PWD/out:/output" open4d-v2d-submission:final \
    /submission/run.sh reproduce --label tier1 --dataset-root /data --output /output
docker run --rm --network none -v "$PWD/out:/output" open4d-v2d-submission:final \
    /submission/run.sh verify --reproduced tier1=/output/tier1/track2_tier1_results_select_1029_0530.csv
```

The simulator is not bitwise deterministic, so reproduced poses and scores differ slightly from the
leaderboard; per-episode policies were chosen from repeated evaluations for this reason.
