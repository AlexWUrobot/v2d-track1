"""
From gsadhas/CARI4D-v2d 2f854c3 (challenge/contact_snap.py), paths changed for our files: KIT and MHR_MODEL env vars, _object.glb.
14-episode validation after floor (13.95): default (per frame, strength 0.5) 14.37, strength 1.0 17.37, --mode episode 12.75.

Contact snap at export: while a hand touches the object, put the object at the hand's distance from the camera.

On the BEHAVE validation set about half of CD-O is the object's position, and its error is mostly along the camera
ray (19.7 cm vs 13.0 cm sideways): the object's own depth is the weak part, while the hands are placed by the body
(and, after floor_constrain.py, without depth drift). Where a hand overlaps the object in the image, slide the object
along its camera ray (t -> lam * t: it keeps projecting to the same pixels) to the lam that brings the hand points
closest to its surface. lam is interpolated over the frames without contact, median-filtered and smoothed.

    python challenge/contact_snap.py --src output/behave_floor/human_object/episodes --out output/behave_snap/episodes

--mode episode applies one lam per episode (the median over contact frames) instead of a per-frame lam.
Run it on the ground truth (--src data/behave_val/gt) as a check: lam should come out close to 1.
"""
import argparse
import os
import os.path as osp
import shutil
import sys

import numpy as np
import torch
import trimesh
from scipy.ndimage import gaussian_filter1d, median_filter

sys.path.insert(0, osp.join(os.environ['KIT'], 'tools/track1'))
from mesh_to_mhr_params import MHR, hand_vertex_weights


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--mode', default='frame', choices=['frame', 'episode'])
    p.add_argument('--overlap', type=float, default=0.02, help='m at the hand: a hand point overlaps the object in the image '
                                                                'when a surface point is within this angle of its ray')
    p.add_argument('--min_points', type=int, default=8, help='overlapping hand points for a frame to count as contact')
    p.add_argument('--min_frames', type=float, default=0.1, help='fraction of contact frames for an episode to be changed')
    p.add_argument('--lam_range', type=float, default=0.3, help='lam searched in 1 +- this')
    p.add_argument('--sigma', type=float, default=10.0, help='frames, smoothing of lam')
    p.add_argument('--strength', type=float, default=0.5, help='fraction of the correction applied; 0.5 matched 1.0 on average on BEHAVE '
                                                                  'and improved 19 of 20 episodes (1.0: 14 of 20)')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mhr = MHR(os.environ['MHR_MODEL'], 'cuda', chunk=128, precision='float32')
    hand_idx = np.flatnonzero(hand_vertex_weights(mhr).cpu().numpy() == 0)
    hand_idx = torch.tensor(hand_idx[np.linspace(0, len(hand_idx) - 1, 512).astype(int)]).cuda()
    lams = torch.linspace(1 - args.lam_range, 1 + args.lam_range, 121, device='cuda').double()
    for f in sorted(x for x in os.listdir(args.src) if x.endswith('.npz') and x.startswith('episode_')):
        stem = f[:-4]
        for g in os.listdir(args.src):
            if g.startswith(stem) and g != f:
                shutil.copy(osp.join(args.src, g), args.out)
        d = dict(np.load(osp.join(args.src, f), allow_pickle=True))
        z = torch.tensor(np.concatenate([d['scales'], d['shape']]))[None].double().cuda()
        pose = torch.tensor(d['pose']).double().cuda()
        hands = torch.cat([mhr.run(pose[s:s + 128], z)[0][:, hand_idx] for s in range(0, len(pose), 128)]) / 1000.0
        mesh = trimesh.load(osp.join(args.src, stem + '_object.glb'), process=False, force='mesh')
        local = torch.tensor(trimesh.sample.sample_surface_even(mesh, 2000, seed=0)[0]).cuda()
        R = torch.tensor(d['object_rotation']).double().cuda()
        t = torch.tensor(d['object_translation']).double().cuda()
        rel = float(d['object_scale']) * torch.einsum('tij,pj->tpi', R, local)       # [T, P, 3] surface minus centre
        T = len(t)
        lam = np.full(T, np.nan)
        for i in range(T):
            obj = rel[i] + t[i]
            # image overlap: angle between the rays, as a distance at the hand
            uh, uo = hands[i] / hands[i].norm(dim=1, keepdim=True), obj / obj.norm(dim=1, keepdim=True)
            ang = torch.cdist(uh, uo).amin(1) * hands[i].norm(dim=1)
            near = hands[i][ang < args.overlap]
            if len(near) < args.min_points:
                continue
            # distance from the overlapping hand points to the surface, for each lam; the closest few points decide
            cand = rel[i][None] + lams[:, None, None] * t[i]                          # [L, P, 3]
            dist = torch.cdist(near[None].expand(len(lams), -1, -1), cand).amin(2)    # [L, N]
            k = max(3, len(near) // 4)
            cost = dist.topk(k, dim=1, largest=False).values.mean(1)
            lam[i] = float(lams[cost.argmin()])
        contact = np.isfinite(lam)
        if contact.mean() < args.min_frames:
            print(f'{stem}: contact {contact.mean():.0%}, unchanged', flush=True)
            np.savez(osp.join(args.out, f), **d)
            continue
        if args.mode == 'episode':
            lam_s = np.full(T, np.median(lam[contact]))
        else:
            idx = np.arange(T)
            lam_s = np.interp(idx, idx[contact], lam[contact])
            lam_s = gaussian_filter1d(median_filter(lam_s, size=15, mode='nearest'), args.sigma, mode='nearest')
        lam_s = 1 + args.strength * (lam_s - 1)
        t_np = d['object_translation'].astype(np.float64)
        d['object_translation'] = (lam_s[:, None] * t_np).astype(np.float32)
        np.savez(osp.join(args.out, f), **d)
        shift = np.abs(lam_s - 1) * np.linalg.norm(t_np, axis=1)
        print(f'{stem}: contact {contact.mean():.0%}, lam median {np.median(lam[contact]):.3f}, '
              f'depth shift mean {100 * shift.mean():.1f} cm', flush=True)


if __name__ == '__main__':
    main()
