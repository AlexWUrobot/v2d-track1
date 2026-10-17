"""Collect the Track 3 submission inputs: best checkpoint, its rollout, and the simulated meshes.

For each evaluation episode, the checkpoint whose rollout best tracks our reconstruction (AUC
against the rollout reference, results/curve_evaluation_<ep>_<run>.tsv, over all --runs) is chosen; on public
episode 0 that ranking matched the ground-truth ranking (r=0.99). Its evaluator outputs are
copied as episode_XXXXXX.{parquet,json}, and checkpoints.json lists the policies.

Meshes are the exact files the simulator used for each object (motion/merged/<seq>/assets),
whose rigid URDFs have a zero origin, so they are in the same body coordinates as the rollout
poses, as the kit requires for Kaggle's mesh registration.

    python scripts/prepare_submission.py --out results/submission_v1
    # then, from the submission kit:
    python tools/pack_submission.py --track track_3 --results <out>/rollouts --meshes <out>/meshes \
        --code-commit "$COMMIT_URL" -o <out>/track3_submission.parquet
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT.parent / "v2d_submission_kit_v2/v2d_submission_kit"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", default=["full250"],
                    help="Training runs to choose from (e.g. full250 seed43); the best checkpoint over all of them wins.")
    ap.add_argument("--select", choices=("auc", "mppe", "rpe", "sr"), default="auc",
                    help="Checkpoint criterion against our reconstruction: highest AUC; lowest MPPE (for the "
                         "RPE/MPPE competitions, where one thrown object costs tens of cm); or 'sr' = passes "
                         "MP-SR, then SP-SR, then highest AUC (for the two success-rate competitions).")
    args = ap.parse_args()
    # TSV columns: steps AUC SP-SR MP-SR RPE_cm MPPE_cm. Larger key wins.
    key = {"auc": lambda r: (float(r[1]),),
           "mppe": lambda r: (-float(r[5]),),
           "rpe": lambda r: (-float(r[4]), -float(r[5])),  # single-object episodes have RPE 0: tie-break on MPPE
           "sr": lambda r: (float(r[3]), float(r[2]), float(r[1]))}[args.select]

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "meshes").mkdir(parents=True)
    (out / "rollouts").mkdir()
    roster = json.loads((KIT / "data/track_3_evaluation_objects.json").read_text())["episodes"]
    results = (ROOT / "results").resolve()
    checkpoints = {}
    for ep, objects in roster.items():
        e = int(ep)
        merged = (ROOT / "motion").resolve() / "merged" / f"t3_evaluation_{e:06d}"
        manifest = json.loads((merged / "manifest.json").read_text())
        if manifest["objects"] != objects:
            raise ValueError(f"episode {e}: simulated objects {manifest['objects']} != roster {objects}")
        mesh_dir = out / "meshes" / f"episode_{e:06d}"
        mesh_dir.mkdir()
        for name in objects:
            src = Path(manifest["assets"][name]["mesh"])
            shutil.copy(src, mesh_dir / f"{name}{src.suffix}")

        candidates = []
        for run in args.runs:
            tsv = results / f"curve_evaluation_{e:03d}_{run}.tsv"
            if not tsv.exists():
                continue
            for line in tsv.read_text().splitlines()[1:]:
                if line:
                    r = line.split("\t")
                    candidates.append((key(r), r[0], run, tsv, r))
        if not candidates:
            raise FileNotFoundError(f"episode {e}: no evaluated checkpoints for runs {args.runs}")
        _, steps, run, tsv, best = max(candidates)
        rows = candidates
        checkpoint = (ROOT / "outputs").resolve() / f"evaluation_{e:03d}_{run}" / f"policy_{steps}.safetensors"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        checkpoints[str(e)] = str(checkpoint)
        rollout = tsv.with_suffix("") / steps
        shutil.copy(f"{rollout}.parquet", out / "rollouts" / f"episode_{e:06d}.parquet")
        shutil.copy(f"{rollout}.metrics.json", out / "rollouts" / f"episode_{e:06d}.json")
        print(f"episode {e:3d}: {len(rows):2d} checkpoints, best {run} {int(steps) // 1_000_000:3d}M "
              f"(vs reconstruction: AUC {float(best[1]):.3f} SP-SR {float(best[2]):.0f} MP-SR {float(best[3]):.0f} "
              f"RPE {float(best[4]):.2f} MPPE {float(best[5]):.2f}), {len(objects)} mesh(es)")
    (out / "checkpoints.json").write_text(json.dumps(checkpoints, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
