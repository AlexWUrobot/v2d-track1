"""Pick one policy per episode among several training runs (seeds) and assemble a results folder.

The choice uses only the evaluator's own metrics, i.e. tracking of the policy's training input, averaged
over the repeated runs from rep_eval.sh. The submitted trajectory of the chosen policy is its run 1,
which was not selected on.

    python scripts/select_seeds.py --tag tier1 --runs train train_s43 train_s44 --out results_select
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="training run folders, e.g. train train_s43")
    ap.add_argument("--base", default="results", help="results folder used for episodes without repeats")
    ap.add_argument("--out", default="results_select")
    args = ap.parse_args()

    work = Path(__file__).resolve().parents[1] / "work" / args.tag
    out = work / args.out
    out.mkdir(exist_ok=True)
    scores: dict[int, dict[str, tuple[float, float, int]]] = {}
    for run in args.runs:
        for path in sorted((work / "rep" / run).glob("ep*_r*.json")):
            ep = int(re.match(r"ep(\d+)_r\d+", path.stem).group(1))
            scores.setdefault(ep, {}).setdefault(run, [])
            scores[ep][run].append(json.loads(path.read_text())["metrics"])
    print(f"{'ep':>3} " + " ".join(f"{r:>18}" for r in args.runs) + "   chosen")
    chosen = {}
    for ep, by_run in sorted(scores.items()):
        means = {r: (float(np.mean([m["add_auc"] for m in ms])), float(np.mean([m["mppe_cm"] for m in ms])), len(ms))
                 for r, ms in by_run.items() if (work / "rep" / r / f"ep{ep:02d}_r1.parquet").is_file()}
        best = max(means, key=lambda r: (means[r][0], -means[r][1]))
        chosen[ep] = best
        cells = [f"{means[r][0]:.3f}/{means[r][1]:5.1f}cm" if r in means else "-" for r in args.runs]
        print(f"{ep:3d} " + " ".join(f"{c:>18}" for c in cells) + f"   {best}")
        src = work / "rep" / best
        stem = f"episode_{ep:06d}"
        shutil.copyfile(src / f"ep{ep:02d}_r1.parquet", out / f"{stem}.parquet")
        shutil.copyfile(src / f"ep{ep:02d}_r1.json", out / f"{stem}.json")
    for path in sorted((work / args.base).glob("episode_*.parquet")):
        ep = int(path.stem.split("_")[1])
        if ep not in chosen:
            shutil.copyfile(path, out / path.name)
            if path.with_suffix(".json").is_file():
                shutil.copyfile(path.with_suffix(".json"), out / path.with_suffix(".json").name)
            chosen[ep] = f"{args.base} (kept)"
    (out / "selection.json").write_text(json.dumps({str(k): v for k, v in sorted(chosen.items())}, indent=1))
    print(f"{len(chosen)} episodes -> {out}")


if __name__ == "__main__":
    main()
