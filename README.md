# Video to Data (V2D)

> An end-to-end pipeline that converts human demonstration videos into simulation-ready assets and physics-grounded robot training data.

**[Documentation](https://nvidia-isaac.github.io/video_to_data/)** · **[Datasets (Hugging Face)](https://huggingface.co/collections/nvidia/video-to-data)** · **[Robotic Grounding Project Page](https://nvidia-isaac.github.io/video_to_data/chord/)** · **[Robotic Grounding Tech Report](https://nvidia-isaac.github.io/video_to_data/chord/chord.pdf)**

![Video to Data pipeline — from human demonstration video through ingestion, reconstruction, and robotic grounding in Isaac Lab to a physics-grounded policy, dataset, and real-robot deployment](docs/figures/v2d_overview.png)

---

## Team Open4D — V2D Challenge 2026: our entries vs. the winners

Technical reports:
- Track 1 (Reconstruction): [reports/Open4D_Track1_Technical_Report.pdf](reports/Open4D_Track1_Technical_Report.pdf)
- Track 2 (Robotic Grounding): [reports/Open4D_Track2_Technical_Report.pdf](reports/Open4D_Track2_Technical_Report.pdf)
- Track 3 (Egocentric): [reports/Open4D_Track3_Technical_Report.pdf](reports/Open4D_Track3_Technical_Report.pdf)

The winners were announced at the CoRL 2026 tutorial (Austin, Nov 12, 2026) on the
[V2D Challenge page](https://nvidia-isaac.github.io/video_to_data/v2d_challenge/). The winners' methods below
are taken from the one-paragraph summaries on that page; their full reports and code were not yet available
when we wrote this.

### Track 1 — Reconstruction (third-person video → MHR body + object pose)

1st place: **Rice RobotPI Lab**, *From Human Videos to Metric 4D Human-Object Reconstruction*.
2nd place: vrobotit (BUPT). Industry Innovation Award: Nickzz (Trekion).

| | Rice RobotPI Lab (1st) | Open4D (ours) |
|---|---|---|
| Base pipeline | CARI4D | CARI4D |
| Human body | **Temporal network trained on FORM-HOI multi-view captures corrects SAM 3D Body over 256-frame windows** | Unchanged; Gaussian smoothing only (σ = 8 frames) |
| Object depth | Predicted hand contacts fix depth along the camera ray | Rule-based slide along the camera ray to hand contact (within 2 cm) or floor rest |
| Object mesh | Unseeded SAM 3D Objects samples, ensembled, selected and averaged without ground truth | One SAM 3D mesh, rescaled from MoGe depth, then re-tracked |
| Ensembling | Over mesh samples | Over FoundationPose tracking runs (GPU-dependent tie-breaking as independent draws) |
| Training | Yes (learned temporal body model) | None; post-hoc geometric rules only |

Our Kaggle scores (final file): CD-H 15.42, CD-O 18.77, ACC-H 0.139, ACC-O 0.072, PEN 0.0039.

### Track 2 — Robotic Grounding (Unitree G1 + Dex3, tiers 1–3)

1st place: **Rice RobotPI Lab**, *From Human Videos to Humanoid Whole-Body Dexterity*.
2nd place and Industry Innovation Award: MBZUAI-RCL Group.

| | Rice RobotPI Lab (1st) | Open4D (ours) |
|---|---|---|
| Controller | **FlashSAC residual policy on a frozen SONIC whole-body controller** | FlashCHORD policy trained from scratch per episode |
| Curriculum | Object-pose reward; object assistance faded over a nine-stage curriculum | Canonical curriculum |
| Noisy references (tiers 2/3) | **LLM readers find stationary intervals, which set the noise model of a MAP trajectory smoother** | Direct retargeting; invisible object frames interpolated |
| Reported result | Success on all 30 Tier 1 tasks | — |

### Track 3 — Egocentric (head-mounted video → Sharpa hands in simulation)

1st place: **richchentw** (Yu-Chuan Chen), *Egocentric Video to Simulator-Ready Object Data*.
2nd place and Industry Innovation Award: DDD.

| | richchentw (1st) | Open4D (ours) |
|---|---|---|
| Metric depth | FoundationStereo; gravity-aligned metric world | Ego stereo depth fused into camera A; GeoCalib gravity alignment |
| Object mesh | **Parametric meshes fitted with nvdiffrast (differentiable rendering)** | SAM 3D from a single reference view |
| Object tracking | Silhouette-and-depth tracker, refined by FoundationPose | FoundationPose + 20-particle re-tracker + symmetry-aware flip filter |
| Policy | One FlashCHORD SAC policy per episode | One FlashSAC policy per episode (same) |
| Submission | **Best of up to 320 rollouts per episode** | One deterministic rollout per checkpoint (25 checkpoints), picked by AUC against our reconstruction |
| Compute | One RTX 5090 laptop | RTX 5080 Laptop / RTX 5070 Ti / L40S |

Our scores (final file): AUC 0.268, SP-SR 0.20, MP-SR 0.00, MPPE 17.96 cm, RPE 25.72 cm, CD-O 0.569.

### Conclusions

| Gap | Winners | Open4D | Takeaway |
|---|---|---|---|
| Learning where the pipeline is weakest | Learned temporal body model (T1), pretrained whole-body controller (T2), differentiable mesh fitting (T3) | Post-hoc rules and ensembling, no training | Our error analysis found the right bottlenecks (object depth, mesh size, thin-object assist), but rule-based fixes hit a lower ceiling than learned or fitted components |
| Human body (T1) | Temporal correction of SAM 3D Body | Smoothing only; CD-H stuck at ~15.4 | Body pose glitches and flips need a temporal model, not more smoothing |
| Object mesh fidelity (T1, T3) | Many mesh samples (T1); parametric fit to depth and silhouette (T3) | Single-view SAM 3D (T3 dust pan 2.3 cm thick vs. 4.5 cm real; AUC 0.42 → 0.27 after dropping the scans) | Mesh size and shape from the whole video was our stated next step; the winners did it |
| Noisy references and anchors (T2, T3) | LLM-selected stationary intervals, anchor frames, hold spans | Fixed rules and a hand-chosen reference frame | Automatic interval and anchor selection is a cheap missing stage |
| Rollout selection (T3) | Best of up to 320 rollouts | 25 rollouts, one per checkpoint | More stochastic rollouts per episode is an easy gain |
| Shared ideas | Hand-contact depth along the camera ray (T1), per-episode FlashSAC policies (T3) | Same | Our core ideas matched the winners; the gap is in the components around them |

---

## Contents

- [Overview](#overview)
- [E2E workflow](#e2e-workflow)
- [Packages](#packages)
- [Prerequisites](#prerequisites)
- [Quickstart](#quickstart)
  - [Video Ingestion Agent](#video-ingestion-agent-video--queryable-action-database)
  - [Reconstruction](#reconstruction-video--3d-data)
  - [Robotic Grounding](#robotic-grounding-data--rl-policy)
  - [FlashCHORD accelerated training](robotic_grounding/flash_chord/README.md)
- [Design philosophy](#design-philosophy)
- [Contributing](#contributing)

---

## Overview

Video to Data (V2D) turns raw human demonstrations into robot-ready training data through three composable stages and a repository-root E2E workflow. Each stage runs independently and writes its artifacts to disk, so you can stop, inspect, cache, and recompose the pipeline at any boundary.

1. **Video Ingestion Agent** — a LangGraph-driven agentic workflow that segments demonstration videos into temporally-bounded action clips, extracts an entity-relation scene graph, and stores per-frame SigLIP-2 embeddings. The result is a queryable action database (`graph.db` + `vector.db`) that lets downstream stages select which clips to process via natural-language retrieval, instead of brute-forcing the full video.
2. **Reconstruction** — containerized vision modules turn the selected RGB (or stereo) clips into per-frame depth, object masks, textured meshes, 6-DoF object poses, and SMPL human body parameters. Multi-view pipelines (`run_mv_hoi_reconstruction`, `run_mv_calibration`) orchestrate the full reconstruction from a rosbag.
3. **Robotic Grounding** — human motion (e.g. Arctic) is retargeted onto the target robot embodiment (Sharpa), then the reconstructed scene and retargeted motion drive Isaac Lab environments trained with RSL-RL PPO to produce deployable policies.

## E2E workflow

An end-to-end workflow serves as a reference for connecting the repository's components into a
complete reconstruction-to-policy pipeline. The included example starts with a raw egocentric
human demonstration captured on an iPhone and continues through reconstruction, retargeting,
source-expert training, demonstration collection, GR00T N1.7 fine-tuning, and closed-loop
evaluation. It has been verified with both floating Sharpa and Vega Sharpa embodiments.

`run_e2e.sh` provides a reproducible launcher that orchestrates the stages and records their state
for inspection and resumption. A companion agentic skill uses the launcher under the hood to
guide setup and execution. The main path trains its own source expert; the bundled tissue-box ONNX
policy is an optional shortcut for users who want to start directly with GR00T fine-tuning.

The complete workflow can run on a single NVIDIA RTX A6000 GPU with 48 GB of VRAM and has also
been verified on NVIDIA L40 and L40S GPUs. Follow the [E2E workflow guide](docs/e2e_workflow.md)
for the runnable tissue-box demo, setup requirements, acceptance gates, and resume behavior.

## Packages

| Package | Role | Runtime |
|---|---|---|
| [`video_ingestion_agent/`](video_ingestion_agent/) | Video → action segments + entity scene graph + frame embeddings. LangGraph pipeline (segment → verify/refine → entity graph → embeddings) plus an EGAgent-style natural-language retrieval agent and an optional Gradio UI. | Python venv + vLLM server |
| [`reconstruction/`](reconstruction/) | Video → depth, masks, meshes, 6D poses, human body. 18 containerized modules + multi-view pipelines. | Docker (per-module images) |
| [`robotic_grounding/`](robotic_grounding/) | RL training on NVIDIA Isaac Lab 2.3.1 with RSL-RL (PPO); motion retargeting utilities. | Docker (`nvcr.io/your-org/your-team`) |
| [`robotic_grounding/flash_chord/`](robotic_grounding/flash_chord/) | Accelerated reference-tracking training with PPO and FlashSAC; [setup and complete example workflow](robotic_grounding/flash_chord/README.md#setup). | Separate Newton / Warp / JAX container |
| [`groot_finetune/`](robotic_grounding/groot_finetune/) | Expert demonstration collection, LeRobot dataset conversion, GR00T N1.7 fine-tuning, and closed-loop evaluation. | Python 3.10 + external Isaac-GR00T checkout |

## Prerequisites

- Docker with GPU support ([install](https://docs.docker.com/engine/install/ubuntu/))
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Python 3.10+
- NVIDIA driver 580.126.09 / CUDA 13.0 recommended (for `robotic_grounding`)

The separate v0.2 multi-view HOI object-reconstruction pipeline is validated on RTX A6000 (SM 86)
and L40S (SM 89). Blackwell GPUs with compute capability 12.0 (`sm_120`),
including RTX PRO 6000 Blackwell, are not supported by the TensorRT and cuVSLAM
versions in `v2d_cusfm`. The reconstruction container build and pipeline
launcher check this before starting; see the
[HOI GPU compatibility notes](reconstruction/modules/v2d_hoi_object_reconstruction/README.md#gpu-compatibility).

## Quickstart

### Video Ingestion Agent (video → queryable action database)

```bash
cd video_ingestion_agent

uv venv .venv && source .venv/bin/activate
uv pip install -e ".[all]"     # vLLM, webapp, benchmark, dev tools

# 1. Start the vLLM server (loads the VLM, ~1 minute)
python scripts/serve.py -c configs/ingestion.yaml

# 2. Ingest a video — segmentation → entity graph → report
python scripts/run_ingestion.py path/to/video.mp4 \
  -c configs/ingestion.yaml --no-verify -o runs/my_run

# 3. Retrieve clips with natural language
python scripts/run_retrieval.py "Find clips where someone picks up a mug" \
  -d outputs/ -c configs/retrieval.yaml

# 4. Or browse interactively in the web UI
python scripts/run_webapp.py
```

See [video_ingestion_agent/README.md](video_ingestion_agent/README.md) for hardware requirements, the full extras list, the verify/refine loop, and batch-ingestion across multiple GPUs. Pre-publication TODOs are tracked in [video_ingestion_agent/docs/release_readiness.md](video_ingestion_agent/docs/release_readiness.md).

### Reconstruction (video → 3D data)

```bash
cd reconstruction

# Install host-side orchestration wrappers (lightweight, no model dependencies)
./scripts/install_pacakages.sh

# Build per-module Docker images
./scripts/build_containers.sh

# Run a minimal video→depth example (MoGe)
python -m v2d.moge.docker.run_download_weights --output_dir data/weights/moge
python -m v2d.moge.docker.run_video_to_depth \
  --video_path modules/v2d_moge/assets/test_video.mp4 \
  --depth_folder data/outputs/moge/depth \
  --intrinsics_folder data/outputs/moge/intrinsics \
  --weights_path data/weights/moge
```

Full multi-view HOI pipeline (rosbag → textured object mesh + SMPL body):

```bash
python -m v2d.pipelines.run_mv_hoi_reconstruction \
  --rosbag_path /data/rosbags/session1 \
  --output_dir  /data/datasets/session1 \
  --calibration_camera_params_path /data/datasets/calibration/extrinsics/edex \
  --obj_mesh_path /data/meshes/object.glb
```

See [reconstruction/README.md](reconstruction/README.md) for the complete module reference, including [Grounding DINO](reconstruction/README.md#v2d_grounding_dino), [SAM2](reconstruction/README.md#v2d_sam2), [FoundationPose](reconstruction/README.md#v2d_foundation_pose), [SAM3D-Body](reconstruction/README.md#v2d_sam3d_body), and others.

### Robotic Grounding (data → RL policy)

**Accelerated training:** use [FlashCHORD's setup and workflow](robotic_grounding/flash_chord/README.md#setup)
for Newton/Warp/JAX training on the included Sharpa and G1 examples. FlashCHORD has its own container and dependencies.

**Quick start:** the from-scratch setup & run guide is
[robotic_grounding/docs/SETUP.md](robotic_grounding/docs/SETUP.md) — it covers the two
Docker images, downloading each dataset from its original public source, the directory
layout, and how to run the full hand→robot retargeting pipeline.

Throughout, `<HMD>` (human-motion-data root) is a directory you choose — e.g.
`~/datasets/human_motion_data` — that holds `mano/` and one subdirectory per dataset
(`taco/`, `hot3d/`, …); see [docs/SETUP.md §4](robotic_grounding/docs/SETUP.md).

```bash
cd robotic_grounding

# One-time host setup (git-lfs, pre-commit) + robot assets (LFS)
bash workflow/setup_deps.sh
git lfs pull

# Build both pipeline images (loader + robotic-grounding) in one shot
python scripts/run_pipeline_docker.py --build-only

# Run the full pipeline on a dataset (download it first per docs/SETUP.md §6).
# <HMD> is the data root holding mano/ and each <dataset>/.
python scripts/run_pipeline_docker.py taco \
    --hmd <HMD> --mano-dir <HMD>/mano --max-sequences 2     # small smoke test
```

Reproduce the sequences end-to-end (arctic / hot3d / taco) in a self-contained
workspace — see [robotic_grounding/docs/EXAMPLE_SEQUENCES.md](robotic_grounding/docs/EXAMPLE_SEQUENCES.md)
for the sequence list and prerequisites:

```bash
HMD=<HMD> ./run_example_sequences.sh        # → RL-ready parquets under <HMD>/example_sequences/<ds>/<ds>_processed/
```

Then enter the Isaac Lab container and train a policy on the retargeted motion:

```bash
./workflow/run.sh build
./workflow/run.sh start [version] [gpu_id]              # build + enter the container
python scripts/rsl_rl/train.py --task Sharpa-V2D-v0    # inside the container
```

See [robotic_grounding/README.md](robotic_grounding/README.md) for retargeting, debug environments, and task definitions.

### Visualizer (retargeting gallery)

Browse retargeted sequences as interactive 3D animations in your browser.

See [robotic_grounding/README.md#visualizer](robotic_grounding/README.md#visualizer) for setup instructions.

## Design philosophy

- **Host orchestration, containerized inference.** The host runs thin Python wrappers that `docker run` each module; all model dependencies live inside their respective images. No CUDA or PyTorch is ever installed on the host.
- **Typed contracts between packages.** Modules communicate through strongly-typed dataclasses in [`v2d_common`](reconstruction/modules/v2d_common/) (`DepthImage`, `CameraIntrinsics`, `Transform3d`, `BoundingBox`, `Mask`) — never raw arrays across package boundaries.
- **File-based dataflow.** Modules write intermediate artifacts to disk (depth PNGs, pose JSONs, mask PNGs, etc.), enabling independent execution, caching, and pipeline composition via [`v2d_pipelines`](reconstruction/modules/v2d_pipelines/).

## Contributing

See the contributing guide in [reconstruction/README.md](reconstruction/README.md#contributing) for adding new reconstruction modules. Each new module must expose a Docker image, a `run_download_weights` entry point (if weights are required), a `run_shell` entry point, and a typed API surface consistent with `v2d_common`.

---

## Open4D V2D Challenge 2026：與第一名的比較（中文版）

英文版見上方〈Team Open4D — V2D Challenge 2026: our entries vs. the winners〉。得獎名單於 CoRL 2026 tutorial（Austin，2026/11/12）公布於 [V2D Challenge 官方頁](https://nvidia-isaac.github.io/video_to_data/v2d_challenge/)；第一名的做法僅根據官方頁的一段摘要整理，其完整報告與程式碼撰寫時尚未取得。

### Track 1：重建

第一名：**Rice RobotPI Lab**〈From Human Videos to Metric 4D Human-Object Reconstruction〉。第二名：vrobotit（北郵）。Industry Innovation Award：Nickzz（Trekion）。

| | Rice（第一名） | Open4D（我們） |
|---|---|---|
| 基礎 | CARI4D | CARI4D |
| **人體** | **用 FORM-HOI 多視角資料訓練時序網路，以 256 幀窗口修正 SAM 3D Body** | 未修改，只做 Gaussian 平滑（σ=8） |
| 物體深度 | 預測手部接觸，沿相機射線修正深度 | 規則式沿射線移到手 2 cm 內，或落到地面 |
| 物體 mesh | SAM 3D Objects 不固定 seed 多次抽樣，不靠真值挑選並平均 | 單次 SAM 3D mesh，依 MoGe 深度縮放後重新追蹤 |
| Ensemble | 對 mesh 樣本 | 對 FoundationPose 追蹤結果（不同 GPU 的 tie-breaking 視為獨立抽樣） |
| 訓練 | 有（學習式時序人體模型） | 無，只用事後幾何規則 |

我們的 Kaggle 分數（最終檔案）：CD-H 15.42、CD-O 18.77、ACC-H 0.139、ACC-O 0.072、PEN 0.0039。

### Track 2：Robotic Grounding（Unitree G1 + Dex3）

第一名：**Rice RobotPI Lab**〈From Human Videos to Humanoid Whole-Body Dexterity〉。第二名兼 Industry Innovation Award：MBZUAI-RCL Group。

| | Rice（第一名） | Open4D（我們） |
|---|---|---|
| 控制架構 | **凍結的 SONIC 全身控制器，FlashSAC 只學 residual** | 每個 episode 從頭訓練 FlashCHORD 策略 |
| 課程 | 獎勵物體姿態，物體輔助分 9 階段逐步撤除 | 標準 curriculum |
| 有噪聲的 reference（tier 2/3） | **LLM 找出靜止區間，以此設定噪聲模型，再做 MAP 軌跡平滑** | 直接 retarget，看不見的物體幀用插值補 |
| 結果 | 自稱 Tier 1 全部 30 個任務成功 | — |

### Track 3：Egocentric

第一名：**richchentw**（Yu-Chuan Chen）〈Egocentric Video to Simulator-Ready Object Data〉。第二名兼 Industry Innovation Award：DDD。

| | richchentw（第一名） | Open4D（我們） |
|---|---|---|
| Metric 深度 | FoundationStereo，重力對齊的 metric 世界 | ego stereo 深度融合到 camera A，GeoCalib 重力對齊 |
| **物體 mesh** | **用 nvdiffrast 擬合參數化 mesh（可微分渲染）** | SAM 3D 單一參考視角生成 |
| 物體追蹤 | silhouette 加深度追蹤器，再用 FoundationPose 精修 | FoundationPose、20 粒子重新追蹤、對稱翻轉過濾 |
| 策略 | 每個 episode 一個 FlashCHORD SAC 策略 | 每個 episode 一個 FlashSAC 策略（相同） |
| **提交** | **每個 episode 最多 320 次 rollout 取最佳** | 25 個 checkpoint 各一次確定性 rollout，依對自身重建的 AUC 挑選 |
| 運算 | 一台 RTX 5090 筆電 | RTX 5080 筆電 / RTX 5070 Ti / L40S |

我們的分數（最終檔案）：AUC 0.268、SP-SR 0.20、MP-SR 0.00、MPPE 17.96 cm、RPE 25.72 cm、CD-O 0.569。

### 結論

| 差距 | 第一名 | Open4D | 啟示 |
|---|---|---|---|
| 在最弱環節用學習或擬合 | 學習式時序人體模型（T1）、預訓練全身控制器（T2）、可微分 mesh 擬合（T3） | 事後規則與 ensemble，無訓練 | 誤差分析找對了瓶頸（物體深度、mesh 尺寸、細長物體 assist），但規則式修正的上限低於學習或擬合 |
| 人體（T1） | 時序修正 SAM 3D Body | 只做平滑，CD-H 卡在約 15.4 | 姿態跳動與翻轉需要時序模型，不是更多平滑 |
| 物體 mesh 精度（T1、T3） | 多次 mesh 抽樣（T1）；依深度與 silhouette 擬合參數化形狀（T3） | 單視角 SAM 3D（T3 dust pan 厚 2.3 cm，實際 4.5 cm；不用掃描 mesh 後 AUC 0.42 → 0.27） | 從整段影片求 mesh 尺寸與形狀是我們寫下的下一步，第一名做到了 |
| 噪聲 reference 與 anchor（T2、T3） | LLM 挑靜止區間、anchor frame、握持區間 | 固定規則與手選參考幀 | 自動挑區間與 anchor 是成本低、但我們缺少的環節 |
| Rollout 挑選（T3） | 最多 320 次取最佳 | 25 次（每個 checkpoint 一次） | 每個 episode 多跑隨機 rollout 是容易的增益 |
| 相同的想法 | 沿相機射線的手部接觸深度（T1）、每 episode 一個 FlashSAC 策略（T3） | 相同 | 核心想法與第一名一致，差距在周邊元件 |
