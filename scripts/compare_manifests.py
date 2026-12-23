"""Check that two manifest builds (e.g. from two machines) agree.

Usage:
  python scripts/compare_manifests.py data/manifests other/manifests

Ids, splits, labels, noise choices, offsets and seeds must match exactly. Values that
come from floating-point audio math may differ slightly across platforms and are
compared with a tolerance. Prints up to 20 mismatches and exits non-zero on any.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOLERANCE = {"achieved_snr_db": 1e-3, "gain": 1e-5, "active_fraction": 1e-3}
KEYS = {
    "utterances.jsonl": "utt_id",
    "noise.jsonl": "noise_id",
    "grid_devel.jsonl": "grid_id",
    "grid_test.jsonl": "grid_id",
}


def load(path: Path, key: str) -> dict[str, dict]:
    """Rows of a JSONL manifest keyed by `key`."""
    with path.open(encoding="utf-8") as f:
        return {r[key]: r for r in map(json.loads, f)}


def compare(a_dir: Path, b_dir: Path) -> list[str]:
    """Return one message per mismatch between the manifests in `a_dir` and `b_dir`."""
    problems = []
    for name, key in KEYS.items():
        a, b = load(a_dir / name, key), load(b_dir / name, key)
        if a.keys() != b.keys():
            problems.append(
                f"{name}: id sets differ ({len(a.keys() - b.keys())} only in A, "
                f"{len(b.keys() - a.keys())} only in B)"
            )
            continue
        worst = {}
        for k, ra in a.items():
            rb = b[k]
            for field in ra.keys() | rb.keys():
                va, vb = ra.get(field), rb.get(field)
                if field in TOLERANCE and isinstance(va, int | float) and isinstance(vb, int | float):
                    worst[field] = max(worst.get(field, 0.0), abs(va - vb))
                    if abs(va - vb) > TOLERANCE[field]:
                        problems.append(f"{name} {k}: {field} {va} vs {vb}")
                elif va != vb:
                    problems.append(f"{name} {k}: {field} differs")
        print(f"{name}: {len(a)} rows compared; max float differences {worst or 'none'}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a_dir", type=Path, help="first manifest directory (A)")
    ap.add_argument("b_dir", type=Path, help="second manifest directory (B)")
    args = ap.parse_args()
    problems = compare(args.a_dir, args.b_dir)
    for p in problems[:20]:
        print("MISMATCH", p)
    print("OK: manifests agree" if not problems else f"FAILED: {len(problems)} mismatches")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
