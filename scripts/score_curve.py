"""Score every synced checkpoint rollout of a public-episode run against ground truth.

Runs on the main PC (needs the project venv) for runs whose checkpoints were evaluated on the
second PC, which records only the evaluator's metrics. Writes results/curve_<tag>_gt.tsv.

    python scripts/score_curve.py public_000_slow05
"""
import json
import sys
from pathlib import Path

from score_episode import reference_poses, score
from score_rollout import rollout_poses

ROOT = Path(__file__).resolve().parent.parent
tag = sys.argv[1]
episode = int(tag.split("_")[1])
res = (ROOT / "results").resolve() / f"curve_{tag}"
ref, names, _ = reference_poses(episode)
rows = ["steps\tAUC\tSP-SR\tMP-SR\tRPE_cm\tMPPE_cm"]
for pq in sorted(res.glob("*.parquet"), key=lambda p: int(p.stem)):
    s = score(rollout_poses(pq, names, "achieved"), ref, names)
    rows.append("\t".join([pq.stem] + [f"{s[k]:.4f}" for k in ("AUC", "SP-SR", "MP-SR", "RPE_cm", "MPPE_cm")]))
out = res.parent / f"curve_{tag}_gt.tsv"
out.write_text("\n".join(rows) + "\n")
print("\n".join(rows))
