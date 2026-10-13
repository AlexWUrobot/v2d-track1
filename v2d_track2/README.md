# V2D Challenge — Track 2 (Robotic Grounding, G1 + Dex3)

Pipeline per tier: released LeRobot episode (SOMA-X human + object) → raw SOMA folder →
`soma_to_g1.py` retarget → FlashCHORD G1 FlashSAC policy per episode → kit `evaluate_policy.py`
→ `pack_submission.py` → Kaggle (4 metric competitions per tier).

Runs on the host without Docker on one 12 GB Blackwell GPU (RTX 5070, sm_120), 16 CPU threads, 32 GB RAM.

## Setup (once)

```bash
# git-lfs (no sudo): static binary into ~/.local/bin, then pull the G1 assets
git lfs install --local
R=robotic_grounding/source/robotic_grounding/robotic_grounding/assets
git lfs pull --include="robotic_grounding/flash_chord/src/flash_chord/assets/meshes/g1/**,robotic_grounding/flash_chord/src/flash_chord/assets/policies/**,$R/human_motion_data/whole_body/**,$R/meshes/g1/**,$R/policies/sonic/**"

# FlashCHORD (JAX/Warp/Newton, CUDA 13 wheels; sm_120 OK)
cd robotic_grounding/flash_chord
uv venv --python 3.11 .venv && VIRTUAL_ENV=$PWD/.venv uv sync --active --frozen --extra train --extra dev
uv pip install --python .venv/bin/python "nvidia-curand>=10.4,<11"   # onnxruntime-gpu needs it
source host_env.sh                                                    # library path for every run

# Retargeting (CPU torch, pinocchio/pink, py-soma-x), in robotic_grounding/.venv-retarget
cd .. && uv venv --python 3.11 .venv-retarget
uv pip install --python .venv-retarget/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu" "numpy>=2.2,<2.4" \
  py-soma-x==0.2.1 pin==3.7.0 pin-pink==4.2.0 coal==3.0.1 eigenpy==3.10.3 cmeel==0.57.3 \
  cmeel-boost==1.87.0.1 cmeel-urdfdom==4.0.1 cmeel-console-bridge==1.0.2.3 cmeel-tinyxml2==10.0.0 \
  cmeel-tinyxml==2.6.2.3 cmeel-assimp==5.4.3.1 cmeel-octomap==1.10.0 cmeel-qhull==8.0.2.1 cmeel-zlib==1.3.1 \
  "qpsolvers[daqp,osqp,proxqp,clarabel]==4.9.0" viser==1.0.15 trimesh scipy tqdm pyarrow pandas \
  usd-core loop-rate-limiters toml huggingface_hub setuptools
uv pip install --python .venv-retarget/bin/python --no-deps --no-build-isolation -e source/robotic_grounding
.venv-retarget/bin/python scripts/setup_soma_assets.py              # pinned SOMA-X body model

# Submission kit (sibling folder ../v2d_submission_kit)
cd ../../v2d_submission_kit && uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt huggingface_hub
```

Dataset (`../video_to_data_challenge`, videos not needed for Tiers 1–2):

```bash
../v2d_submission_kit/.venv/bin/python -I -c "from huggingface_hub import snapshot_download as d; \
  d('nvidia/video_to_data_challenge', repo_type='dataset', local_dir='../video_to_data_challenge', \
  allow_patterns=['track_2/*'], ignore_patterns=['*/videos/*'])"
```

## Run one tier

```bash
cd v2d_track2
scripts/prep_tier.sh tier_1_multiview_caption tier1      # ~1 min/episode on CPU
scripts/train_tier.sh tier1                               # one policy per episode (GPU)
scripts/eval_tier.sh tier1                                # kit evaluator + local leaderboard scores
COMMIT_URL=https://github.com/<you>/<repo>/commit/<sha> scripts/pack_tier.sh tier1
```

Tier 2: the same with `tier_2_synthetic_noise tier2`. Every script skips work already done,
and accepts episode numbers to restrict it (`scripts/train_tier.sh tier1 3 7`).

### 12 GB GPU settings (`train_tier.sh`)

| | Stock recipe (48 GB) | Here |
|---|---|---|
| Worlds | 2048 | 1024 (2048 runs out of memory) |
| Replay | 10M | 1M (~8.8 GB VRAM total) |
| Steps/episode | 350M (~6 h here) | `STEPS`: 96M in `run_all.sh` (~1.8 h); 24M gave mean AUC 0.22, too short |
| Curriculum | absolute thresholds for 350M | rescaled to `STEPS`, same stage fractions |

The curriculum must be rescaled: its first 10% trains with full virtual object assistance
(VOC 1.0), which is switched off from 60% on and at evaluation. With the stock thresholds a
short run never leaves that first stage.

Ground-only episodes ship an empty support stage that FlashCHORD rejects; they train with
`scene.support=false`.

## Checks built into the pipeline

- `score_local.py` uses the kit's own frame conversion and metric code, so its numbers equal
  the packer's and Kaggle's. It works on any subset of episodes (the packer needs all 30).
- The frame-conversion residual it prints must stay ~0 mm: the packer rejects an evaluator
  reference that is not one rigid transform (≤1 mm, ≤1 mrad) from the tier input. If you
  denoise Tier 2 (or reconstruct Tier 3) and train on that, pass your trajectory with
  `FRAME_REFERENCES=<dir>` (one `episode_XXXXXX.npz` per episode, see the kit's Track 2 guide).

## Submitting

1. Kaggle account → <https://www.kaggle.com/settings/api> → generate a token, save it as
   `~/.kaggle/access_token` (`chmod 600`).
2. Open and accept the rules of the 4 competitions of the tier (links in
   `../v2d_submission_kit/tracks/track_2/README.md`). Check with
   `cd ../v2d_submission_kit && .venv/bin/python submit/v2d_submit.py --track track_2_tier1 --check-entry`.
3. Commit and push this code; use its `https://github.com/<you>/<repo>/commit/<sha>` URL as
   `COMMIT_URL`. For a private repo, add `Nvidia-V2D-Challenge` as a collaborator.
4. `scripts/pack_tier.sh tier1` packs the CSV and dry-runs the upload; then run the upload
   command it prints. `--wait` polls until Kaggle scores it; resume with
   `submit/v2d_submit.py --track track_2_tier1 --poll-receipt <receipt.json>`.

A valid Track 2 entry has one submission per tier (Tier 3 = your own reconstruction from the
exo videos, e.g. CARI4D, passed via `FRAME_REFERENCES`).
