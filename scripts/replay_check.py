"""Open-loop check: drive the hands along the reference (zero policy residual, no virtual object assist)
with the training physics, and report whether each object is moved/lifted as the reference says.
Separates "the reference grasp cannot work in sim" from "the policy fails to learn it".

  scripts/flash.sh exec python /path/scripts/replay_check.py <parquet_dir> [voc_scale] [hydra overrides...]
"""
import sys

import numpy as np
import warp as wp
from hydra import compose, initialize_config_dir

from flash_chord.configuration import instantiate_typed
from flash_chord.embodiments.base import Embodiment
from flash_chord.runtime.replay import ReplayConfig, ReplayRunner
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.scene.setup import setup_scene

parquet, voc = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
with initialize_config_dir(config_dir="/workspace/src/flash_chord/configs", version_base=None):
    cfg = compose("replay", overrides=[
        f"task.parquet='{parquet}'", "sim=rl", "sim.fps=20.254119873046875", "sim.substeps=5",
        "task.motion_speed=1.0", "scene=train", "scene.world_count=1", "collision=training",
        f"replay.voc_scale={voc}", *sys.argv[3:]])
embodiment = instantiate_typed(cfg.embodiment, Embodiment)
collision = instantiate_typed(cfg.collision, CollisionPolicy)
rc = instantiate_typed(cfg.replay, ReplayConfig)
setup = setup_scene(
    parquet=cfg.task.parquet, control_fps=rc.sim.fps, motion_speed=cfg.task.motion_speed,
    embodiment=embodiment, collision=collision, world_count=1, include_support=cfg.scene.support,
    decompose_objects=cfg.scene.decompose_objects, object_scale_min=cfg.scene.object_scale_min,
    object_scale_max=cfg.scene.object_scale_max, object_scale_seed=cfg.scene.object_scale_seed,
    contact_friction=cfg.scene.get("contact_friction", 1.0),
    object_free_joint_damping=cfg.scene.get("object_free_joint_damping", 0.0),
    source_frame_playback=bool(cfg.task.get("source_frame_playback", False)),
    motion_start_frame=int(cfg.task.get("motion_start_frame", 0)),
    motion_end_frame=int(cfg.task.get("motion_end_frame", -1)))
runner = ReplayRunner(setup.scene, setup.reference, rc, device="cuda:0")
runner.reset(0)
ids = runner.command.body_ids_w.numpy().reshape(-1)
achieved, target = [], []
for f in range(setup.reference.num_frames):
    runner.step(f)
    q = runner.state_0.body_q.numpy()
    achieved.append(q[ids, :3].copy())
    target.append(runner.command.body_target_pos_w.numpy().reshape(-1, 3)[: len(ids)].copy())
wp.synchronize()
a, r = np.array(achieved), np.array(target)
print(f"VOC={voc} frames={len(a)} njmax={rc.sim.njmax}")
bad = np.flatnonzero(~np.isfinite(a).all(axis=(1, 2)))
if len(bad):
    print(f"NON-FINITE from frame {bad[0]} (of {len(a)})")
    a = a[: bad[0]]; r = r[: bad[0]]
for b in range(len(ids)):
    lift_a = (a[:, b, 2].max() - a[0, b, 2]) * 100
    lift_r = (r[:, b, 2].max() - r[0, b, 2]) * 100
    err = np.linalg.norm(a[:, b] - r[:, b], axis=1) * 100
    print(f"object {b}: achieved lift {lift_a:5.1f} cm (reference {lift_r:5.1f}); moved {np.linalg.norm(a[:, b] - a[0, b], axis=1).max() * 100:5.1f} cm; "
          f"median error {np.median(err):5.1f} cm, max {err.max():5.1f} cm")
