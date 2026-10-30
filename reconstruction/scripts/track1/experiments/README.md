# Track 1 validation experiments

Probes run on the 14 validation episodes (ground truth in `data/t1val/gt/`). Run from `reconstruction/` inside the
`v2d_cari4d` image; each script's docstring gives its command line. Most results were negative (the re-track is the exception) and are kept so the
same ideas are not retried.

| Script | Question | Result |
|---|---|---|
| `align_frame_probe.py` | Smooth only the alignment frame's pose | Worse in every variant (CD-H 8.21 -> 8.3..31.6) |
| `gvhmr_transfer.py` | Does GVHMR (video body model) track the torso better? | No: torso spread 3.5 deg vs ours 2.1; transfer CD-H 7.18 -> 8.3..11.0 |
| `acc_floor.py` | How low can ACC go (smoothed ground truth)? | Ours 0.1365 / 0.0555 vs frozen 0.142 / 0.061 |
| `acc_sweep*.py` | Smoothing grids for ACC-H / ACC-O | Round 4: every variant within 0.15% of v11 |
| `depth2_prep.py`, `depth2_eval.py` | Second depth model for the object camera scale | Depth Pro 14.10, Depth Anything V2 28.5 vs MoGe 13.26 CD-O |
| `k_curve14.py`, `k_oracle*.py` | CD-O as a function of the object camera scale | Ideal per-episode scale 9.52 vs 15.94 unscaled |
| `retrack_prep.py`, `retrack_remote.sh` | Re-track (FoundationPose + refinement) with the mesh scaled by the scale-check ratio | 7 eps CD-O 15.52 -> 11.43 (v8 post-hoc camscale 12.86); same-GPU control reproduces the base exactly; sqrt(ratio) 14.15 and ratio^1.5 12.42 vs 11.53 on eps 3/13/18 |

`lifan_pc/` holds the GVHMR and depth-model Docker setup used on an RTX 5070 (sm_120) machine.
GVHMR and the SMPL/SMPL-X models are non-commercial research licenses.
