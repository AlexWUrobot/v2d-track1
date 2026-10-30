"""Second-opinion depth: per exported frame, two metric depth models; medians inside the visible object mask and
the person mask. Object/person depth ratio is what matters (the scorer aligns on the person).
    python depth2_run.py /t1val/depth2 /t1val/videos"""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, DepthProForDepthEstimation, DepthProImageProcessorFast

d2, vids = Path(sys.argv[1]), Path(sys.argv[2])
frames = json.load(open(d2 / "frames.json"))
models = {
    "dav2": ("depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf", AutoImageProcessor, AutoModelForDepthEstimation),
    "depthpro": ("apple/DepthPro-hf", DepthProImageProcessorFast, DepthProForDepthEstimation),
}
out = {}
for mname, (repo, P, M) in models.items():
    proc = P.from_pretrained(repo)
    model = M.from_pretrained(repo, torch_dtype=torch.float16).cuda().eval()
    for ep, rows in frames.items():
        if not rows:
            continue
        m = np.load(d2 / f"masks_ep{int(ep):03d}.npz")
        cap = cv2.VideoCapture(str(vids / f"episode_{int(ep):06d}.mp4"))
        for k, r in enumerate(rows):
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, bgr = cap.read()
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inp = proc(images=img, return_tensors="pt").to("cuda")
            inp = {kk: (v.half() if v.dtype == torch.float32 else v) for kk, v in inp.items()}
            with torch.no_grad():
                o = model(**inp)
            depth = proc.post_process_depth_estimation(o, target_sizes=[img.size[::-1]])[0]["predicted_depth"].float().cpu().numpy()
            obj, per = m["obj"][k], m["person"][k]
            out.setdefault(ep, [{} for _ in rows])[k].update({f"{mname}_obj": float(np.median(depth[obj])),
                                                             f"{mname}_person": float(np.median(depth[per]))})
        print(mname, "ep", ep, "done", flush=True)
    del model; torch.cuda.empty_cache()
json.dump(out, open(d2 / "depth2_out.json", "w"))
print("ALL_DONE")
