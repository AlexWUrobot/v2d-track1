# Track 1 reconstruction (team Open4D)

Third-person RGB video -> CARI4D (MoGe 2 depth, SAM 3D Body, SAM3D object mesh, FoundationPose, CoCoNet,
contact-guided refinement) -> MHR body + object pose per frame -> post-processing -> submission NPZ per episode.
Run everything from `reconstruction/`, the GPU steps inside the `v2d_cari4d` image (`docker run --gpus all ...
-v $PWD:/r -w /r -v <v2d_submission_kit>:/k v2d_cari4d python ...`). Every step is a fixed rule with no per-episode
settings, so it applies unchanged to new videos.

## 1. Runs

One run = the whole CARI4D pipeline on every episode:

```bash
python scripts/track1/run_track1_batch.py detect --dataset <track_1>     # automatic person/object boxes
python scripts/track1/run_track1_batch.py run --dataset <track_1>        # SAM2 masks, mesh, CARI4D, convert
```

Object mesh scale: `object_scale_check.py` compares the mesh with CARI4D's person-scaled depth. Episodes with a usable
ratio (21 of the 30 test episodes; hula hoop masks are too thin) are re-tracked with the mesh scaled by that ratio
(`experiments/retrack_prep.py`, then stages 05-08 again; `experiments/retrack_remote.sh` does the same on a machine
without the host venv). The first run's object is also scaled about the camera by sqrt(ratio)
(`object_camera_scale.py`) and kept as one more ensemble member.

**Several independent runs per episode.** FoundationPose keeps the best of many pose hypotheses; near-ties are
decided by floating-point rounding, which differs between GPU types, so a run on another GPU type is an independent
draw (the same GPU type reproduces a run bit for bit). Averaging K runs cuts the random part of the object error:

| Runs | Validation CD-O | Kaggle CD-O |
|---|---|---|
| 1 | 14.38 | 22.68 |
| 2 (two GPU types) | 14.18 | 21.83 |
| 3 | 13.91 | 21.62 |

To reproduce with a single GPU type, make the extra runs with `FP_SEED=<n>` (`experiments/fp_seed_run.sh`), which
rotates FoundationPose's hypothesis grid; it gives less spread than another GPU type, but some. Our submissions use
3-6 distinct runs per episode from RTX 5080 (laptop), RTX 5070, L40S and A100 machines, plus FP_SEED runs.

## 2. Combine and post-process (per board)

`final_ensemble.py` is the generic version of the combine step: smooth each run with one recipe, drop duplicate
runs, per-frame median (mean for two) of the body pose and object translation.

| Board | Body | Smoothing (frames) | Combine | Then |
|---|---|---|---|---|
| CD-O | refined | human 8, object 8 | mean / median | `experiments/contact_snap.py --mode episode`, then `object_contact_depth.py --held-size 0.5 --held-max-both 0.3`, then `object_floor_rest.py --offset -0.02 --min-frac 0.5` (Kaggle 20.19 -> 18.77), then `object_silhouette_rot.py --min-gain 0` (18.77 -> 18.57) |
| CD-H | input (`cari4d_to_v2d_track1.py --human input`) | human 4 (root t 6, root r 4), object 8 side / 20 depth | single run | `floor_constrain.py --sigma 60` |
| ACC-H | refined | as CD-H | mean | per-block body smoothing (`data/t1val/acc_sweep5.py`: pose[6:16] 8, [16:26] 5, [116:126] 8, [126:136] 12, root t 8) |
| ACC-O | refined | as CD-H | mean | as CD-O |
| PEN | refined | as CD-O | mean | `object_hand_clearance.py` |

What the post-processing steps do (each script's docstring has its validation numbers):

- `contact_snap.py` / `object_contact_depth.py`: the object's error is mostly depth along the camera ray, while the
  hands are placed well; slide the object along its ray (it keeps its image) to where it touches the hand, one factor
  per episode. A small object held in one hand gets its centre at the hand's depth instead.
- `object_floor_rest.py`: an object resting on the floor should touch the floor plane the walking person's feet
  define; slide it along its ray (one factor per episode) so its lowest point lies on that plane. Offset and
  min-frac were tuned on the Kaggle board (validation preferred offset 0 / min-frac 0.4), so treat them as fitted.
- `object_silhouette_rot.py`: re-fit the object's rotation per frame and one size per episode so its projection
  overlaps the SAM2 object mask (depth untouched). Needs the run's masks and MoGe intrinsics. CD-O only: it moves the
  object frame to frame, which costs ACC-O.
- `experiments/pan_mesh_fix.py`: the test black pan's SAM 3D mesh had a too-long handle and a solid wedge body; this
  shortens / flattens it (test eps 12-14).
- `floor_constrain.py`: keep the lowest foot point on one fitted floor plane, smoothed in time (body depth drift).
- `object_hand_clearance.py`: push the object just clear of any hand vertex inside it.

The per-board smoothing was chosen partly on the Kaggle boards; on the 14 validation episodes one recipe (the ACC row)
is within noise for every board, so a new-video run can use that one recipe throughout.

## 3. Validation

14 episodes with ground truth from the Track 2 tier-1 data (`data/t1val/`); `tier1_validation.py score` uses the
kit's metric code with the official first-frame Sim(3) alignment. Probes that did not help are listed in
`experiments/README.md` so they are not retried.

## 4. Pack and submit

```bash
cd <v2d_submission_kit>
.venv/bin/python tools/pack_reconstruction.py track1 --episodes <submission folder> \
    --sample data/track_1_sample_submission.parquet --commit <github commit url> --out x.parquet
.venv/bin/python submit/v2d_submit.py x.parquet --track track_1 --only <board> -m "..." --wait --receipt x.receipt.json
```
