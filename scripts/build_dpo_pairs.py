"""Build DPO preference pairs from the SFT adapter's candidates (data/dpo/*.jsonl).

Usage:
  python scripts/build_dpo_pairs.py --dir data/dpo

Pair types (all audio from the train split; noise from ESC-50 train folds):
  noise_silence   noise-only clip:      chosen = ""                 rejected = invented text
  speech_fix      speech, bad output:   chosen = gold transcript    rejected = output with CER > 0.3
                                                                                or >= 2 extra words
  speech_not_silent  speech:            chosen = gold transcript    rejected = "" (false refusal)
The speech_not_silent pairs stop the policy from learning that silence is always preferred.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from anr.metrics import char_edits, normalize_text
from anr.mixing import derive_seed

N_NOT_SILENT = 1000
DPO_PAIRS_VERSION = "dpo-pairs-v1"


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/dpo")
    args = ap.parse_args()
    d = Path(args.dir)
    utts = {u["utt_id"]: u for u in read_jsonl(Path("data/manifests/utterances.jsonl"))}
    pairs = []
    for n in read_jsonl(d / "noise.jsonl"):
        if normalize_text(n["hyp"]):
            pairs.append(
                {
                    "pair_id": f"noise-{n['noise_id']}",
                    "type": "noise_silence",
                    "lang": "en",
                    "audio": {"kind": "noise", "noise_id": n["noise_id"]},
                    "chosen": "",
                    "rejected": n["hyp"],
                }
            )
    speech = read_jsonl(d / "speech.jsonl")
    for s in speech:
        ref = utts[s["utt_id"]]["text"]
        extra = len(normalize_text(s["hyp"], s["lang"]).split()) - len(normalize_text(ref, s["lang"]).split())
        if char_edits([ref], [s["hyp"]], s["lang"]).rate > 0.3 or extra >= 2:
            pairs.append(
                {
                    "pair_id": f"fix-{s['utt_id']}",
                    "type": "speech_fix",
                    "lang": s["lang"],
                    "audio": {
                        "kind": "speech",
                        **{k: s[k] for k in ("utt_id", "snr_db", "noise_id", "offset", "seed")},
                    },
                    "chosen": ref,
                    "rejected": s["hyp"],
                }
            )
    order = sorted(speech, key=lambda s: derive_seed(0, "dpo-not-silent", s["utt_id"]))[:N_NOT_SILENT]
    for s in order:
        pairs.append(
            {
                "pair_id": f"speak-{s['utt_id']}",
                "type": "speech_not_silent",
                "lang": s["lang"],
                "audio": {
                    "kind": "speech",
                    **{k: s[k] for k in ("utt_id", "snr_db", "noise_id", "offset", "seed")},
                },
                "chosen": utts[s["utt_id"]]["text"],
                "rejected": "",
            }
        )
    rng = np.random.default_rng(0)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    path = d / "pairs.jsonl"
    path.write_text(
        "".join(json.dumps({**p, "version": DPO_PAIRS_VERSION}, ensure_ascii=False) + "\n" for p in pairs),
        encoding="utf-8",
    )
    summary = {
        "version": DPO_PAIRS_VERSION,
        "n_pairs": len(pairs),
        "by_type": dict(collections.Counter(p["type"] for p in pairs)),
        "by_type_lang": {
            f"{t}/{lang}": n
            for (t, lang), n in sorted(collections.Counter((p["type"], p["lang"]) for p in pairs).items())
        },
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (d / "pairs_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
