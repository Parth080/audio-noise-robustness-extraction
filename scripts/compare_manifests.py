"""Check that two manifest builds (e.g. Mac vs Kaggle) agree.

Usage:
  python scripts/compare_manifests.py data/manifests other/manifests

Ids, splits, labels, noise choices, offsets and seeds must match exactly. Values that
come from floating-point audio math may differ slightly across platforms and are
compared with a tolerance. Exits non-zero on any mismatch.
"""

from __future__ import annotations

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
    return {r[key]: r for r in map(json.loads, path.open(encoding="utf-8"))}


def compare(a_dir: Path, b_dir: Path) -> list[str]:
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
    problems = compare(Path(sys.argv[1]), Path(sys.argv[2]))
    for p in problems[:20]:
        print("MISMATCH", p)
    print("OK: manifests agree" if not problems else f"FAILED: {len(problems)} mismatches")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
