"""Pack every clip referenced by the manifests into parquet shards.

Usage:
  python scripts/pack_audio.py --manifests data/manifests --raw artifacts/data/raw --out artifacts/packed

Writes <out>/data/audio/<source>/<source>-NNNNN.parquet and <out>/data/audio/pack.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from anr.data.pack import PACK_VERSION, pack


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--raw", default="artifacts/data/raw")
    ap.add_argument("--out", default="artifacts/packed")
    args = ap.parse_args()
    man, raw, out = Path(args.manifests), Path(args.raw), Path(args.out) / "data" / "audio"

    items = [{**u, "id": u["utt_id"]} for u in read_jsonl(man / "utterances.jsonl")]
    items += [{**n, "id": n["noise_id"]} for n in read_jsonl(man / "noise.jsonl") if n["status"] == "ok"]
    by_source: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_source[it["source"]].append(it)

    summary = {"pack_version": PACK_VERSION, "sources": {}}
    for source, its in sorted(by_source.items()):
        its.sort(key=lambda r: r["id"])
        print(f"packing {source}: {len(its)} clips", flush=True)
        index = pack(raw, its, out / source, source)
        shards = sorted({r["shard"] for r in index})
        summary["sources"][source] = {
            "clips": len(index),
            "per_split": dict(Counter(it["split"] for it in its)),
            "shards": {s: hashlib.sha256((out / source / s).read_bytes()).hexdigest() for s in shards},
            "bytes": sum((out / source / s).stat().st_size for s in shards),
        }
    (out / "pack.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "shards"} for k, v in summary["sources"].items()},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
