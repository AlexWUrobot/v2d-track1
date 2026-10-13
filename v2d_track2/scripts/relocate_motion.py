"""Rewrite the absolute asset paths stored in retargeted motion parquets after copying them
to another machine or folder (soma_to_g1.py records object URDF/mesh paths absolutely, and
FlashCHORD fails with an XML ParseError when the URDF path does not exist).

    python scripts/relocate_motion.py --old /home/lifan --new /home/sean work/tier1/motion work/tier2/motion
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def replace(value, old: str, new: str):
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [replace(v, old, new) for v in value]
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("roots", nargs="+", type=Path)
    args = ap.parse_args()
    for root in args.roots:
        for path in sorted(root.rglob("data.parquet")):
            table = pq.read_table(path)
            changed = 0
            for i, field in enumerate(table.schema):
                if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
                        or (pa.types.is_list(field.type) and pa.types.is_string(field.type.value_type))):
                    continue
                values = table.column(i).to_pylist()
                new_values = [replace(v, args.old, args.new) for v in values]
                if new_values != values:
                    table = table.set_column(i, field, pa.array(new_values, type=field.type))
                    changed += 1
            if changed:
                pq.write_table(table, path)
            print(f"{path}: {changed} column(s) rewritten")


if __name__ == "__main__":
    main()
