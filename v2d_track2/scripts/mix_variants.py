"""Per episode, keep the policy that tracks its own training input best, across variants of a tier.

Each variant (e.g. work/tier3 and work/tier3_clean) has its own policy, evaluator result and frame
reference per episode. The choice uses the evaluator's own metric only (rollout vs that policy's
input reference, metrics.mppe_cm in the result JSON), never the clean trajectory. The chosen
episode's result and frame reference are copied together, so the packer's per-episode frame check
still holds.

    python scripts/mix_variants.py --variants work/tier3 work/tier3_clean --refs frame_references_aligned \
        --out work/tier3_mix
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", type=Path, required=True)
    ap.add_argument("--refs", default="frame_references_aligned", help="frame reference folder inside each variant")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    (args.out / "results").mkdir(parents=True, exist_ok=True)
    (args.out / args.refs).mkdir(parents=True, exist_ok=True)
    stems = sorted({p.stem for v in args.variants for p in (v / "results").glob("episode_*.parquet")})
    pick = {}
    for stem in stems:
        scored = []
        for v in args.variants:
            report = v / "results" / f"{stem}.json"
            if report.is_file() and (v / args.refs / f"{stem}.npz").is_file():
                scored.append((json.loads(report.read_text())["metrics"]["mppe_cm"], v))
        mppe, best = min(scored, key=lambda x: x[0])
        for ext in ("parquet", "json"):
            shutil.copyfile(best / "results" / f"{stem}.{ext}", args.out / "results" / f"{stem}.{ext}")
        shutil.copyfile(best / args.refs / f"{stem}.npz", args.out / args.refs / f"{stem}.npz")
        pick[stem] = {"variant": best.name, "own_input_mppe_cm": round(mppe, 2)}
    (args.out / "selection.json").write_text(json.dumps(pick, indent=1))
    counts = {v.name: sum(p["variant"] == v.name for p in pick.values()) for v in args.variants}
    print(f"{len(pick)} episodes -> {args.out}: {counts}")


if __name__ == "__main__":
    main()
