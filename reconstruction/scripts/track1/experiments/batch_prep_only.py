"""run_track1_batch.py run, stopping before CARI4D: SAM2 masks, the mask H5 and each object's mesh only, so CARI4D can
run on other machines (retrack_remote.sh) from the same work folder. Same arguments as run_track1_batch.py run:
    python scripts/track1/experiments/batch_prep_only.py --dataset data/t1val2/dataset --work data/t1val2   (host venv)
Episodes report "failed: CARI4D left to a remote machine" in batch_status.json; that is expected."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_track1_batch as batch  # noqa: E402


def remote(**_):
    raise RuntimeError("CARI4D left to a remote machine")


batch.run_inference = remote
sys.argv = [sys.argv[0], "run"] + sys.argv[1:]
batch.main()
