"""Build extractor (Job 2) datasets from SLURP gold transcripts and noise-only transcripts.

Usage:
  python scripts/build_slu_data.py --noise-dir data/slu --out artifacts/slu/data

Per split (train, devel, test):
  - one example per unique SLURP sentence: gold transcript -> gold intent and slots
  - one abstain example per noise-only clip of that split's ESC-50 fold: Whisper's transcript
    of the noise (no speech present) -> abstain
  - train also gets the empty transcript -> abstain
The noise-only transcripts in data/slu/ were made with baseline Whisper large-v3-turbo on the
laptop (scripts/transcribe_noise.py, forced English, greedy).
Test examples are the oracle-transcript control: extraction from perfect transcripts.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from anr.slu import PROMPT_VERSION, example


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--utterances", default="data/manifests/utterances.jsonl")
    ap.add_argument(
        "--noise-dir", required=True, help="dir with noise_<split>.jsonl from transcribe_noise.py"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    utts = [u for u in read_jsonl(Path(args.utterances)) if u["source"] == "slurp"]
    summary = {"prompt_version": PROMPT_VERSION, "splits": {}}
    for split in ("train", "devel", "test"):
        seen, rows = set(), []
        for u in sorted((u for u in utts if u["split"] == split), key=lambda u: u["utt_id"]):
            if u["sentence_id"] in seen:  # several recordings share one sentence; keep one text example
                continue
            seen.add(u["sentence_id"])
            rows.append(
                {
                    **example(u["text"], u["intent"], u["slots"], u["sentence_id"]),
                    "kind": "command",
                    "intent": u["intent"],
                }
            )
        noise = read_jsonl(Path(args.noise_dir) / f"noise_{split}.jsonl")
        rows += [
            {**example(n["hyp"], None, [], f"noise-{n['noise_id']}"), "kind": "noise_only", "intent": None}
            for n in noise
        ]
        if split == "train":
            rows.append({**example("", None, [], "empty"), "kind": "empty", "intent": None})
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        kinds = collections.Counter(r["kind"] for r in rows)
        summary["splits"][split] = {
            "rows": len(rows),
            "kinds": dict(kinds),
            "intents": len({r["intent"] for r in rows if r["intent"]}),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
