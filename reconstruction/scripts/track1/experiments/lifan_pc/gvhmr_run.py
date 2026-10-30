"""GVHMR on one validation video with our camera intrinsics and a static camera; no rendering.
    python /scripts/gvhmr_run.py <video.mp4> <out_root> <intrinsics.json> <episode>"""
import json, sys
from pathlib import Path
import torch

video, out_root, kjson, ep = sys.argv[1:5]
K = torch.tensor(json.load(open(kjson))[ep]["K"], dtype=torch.float32)
sys.argv = [sys.argv[0], "--video", video, "--output_root", out_root, "-s"]
import torch.nn as nn
import ultralytics.nn.modules.block as ub, ultralytics.nn.modules.conv as uc, ultralytics.nn.modules.head as uh
import ultralytics.nn.tasks as ut
# the YOLO checkpoint pickles these layer classes; allow exactly them and keep weights_only loading on
torch.serialization.add_safe_globals([nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.MaxPool2d,
                                      nn.Upsample, ub.Bottleneck, ub.C2f, ub.DFL, ub.SPPF, uc.Concat, uc.Conv, uh.Detect,
                                      ut.DetectionModel])
import hydra
import tools.demo.demo as D
from hmr4d.utils.net_utils import detach_to_cpu

D.estimate_K = lambda w, h: K.clone()            # load_data_dict calls this when f_mm is not given
cfg = D.parse_args_to_cfg()
D.run_preprocess(cfg)
data = D.load_data_dict(cfg)
if not Path(cfg.paths.hmr4d_results).exists():
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().cuda()
    with torch.no_grad():
        pred = detach_to_cpu(model.predict(data, static_cam=True))
    torch.save(pred, cfg.paths.hmr4d_results)
pred = torch.load(cfg.paths.hmr4d_results)
print(cfg.paths.hmr4d_results, list(pred))
print("K used", pred["K_fullimg"][0].tolist())

# camera-frame SMPL-X body joints 0..21 (SMPL order) for the comparison with our MHR body
from hmr4d.utils.smplx_utils import make_smplx
import numpy as np
smplx = make_smplx("supermotion").cuda()
with torch.no_grad():
    out = smplx(**{k: v.cuda() for k, v in pred["smpl_params_incam"].items()})
np.savez(Path(out_root) / f"gvhmr_ep{int(ep):03d}.npz", joints=out.joints[:, :22].cpu().numpy(),
         vertices_mean=out.vertices.mean(1).cpu().numpy(), K=pred["K_fullimg"][0].numpy(),
         **{f"incam_{k}": v.numpy() for k, v in pred["smpl_params_incam"].items()},
         **{f"global_{k}": v.numpy() for k, v in pred["smpl_params_global"].items()})
print("saved joints", out.joints.shape)
