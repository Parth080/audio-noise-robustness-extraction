"""Build DPO preference pairs from the SFT adapter's candidate transcripts.

Reads `speech.jsonl` and `noise.jsonl` from `--dir` (written by scripts/make_dpo_candidates.py)
plus the utterance manifest for gold transcripts, and writes `pairs.jsonl` and
`pairs_summary.json` back to `--dir`.

Usage:
  python scripts/build_dpo_pairs.py --dir data/dpo

Pair types (all audio comes from the train split; noise from the ESC-50 train folds):
  noise_silence      noise-only clip:      chosen = ""                rejected = any invented text
  speech_fix         speech, bad output:   chosen = gold transcript   rejected = output with CER > 0.3
                                                                                 or >= 2 extra words
  speech_not_silent  speech:               chosen = gold transcript   rejected = "" (false refusal)

The speech_not_silent pairs stop the policy from learning that silence is always preferred.
Pairs store the audio recipe (utterance, noise, SNR, offset, seed), not audio; the trainer
rebuilds each clip from it.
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

DPO_PAIRS_VERSION = "dpo-pairs-v1"
N_NOT_SILENT = 1000  # speech_not_silent pairs, drawn by a seeded order over all speech candidates
FIX_CER_ABOVE = 0.3  # a speech output is "bad" if its CER exceeds this ...
FIX_EXTRA_WORDS = 2  # ... or it has at least this many more words than the gold transcript
AUDIO_RECIPE_KEYS = ("utt_id", "snr_db", "noise_id", "offset", "seed")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def speech_audio(candidate: dict) -> dict:
    """Audio recipe of a speech candidate, as stored in a pair."""
    return {"kind": "speech", **{k: candidate[k] for k in AUDIO_RECIPE_KEYS}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DPO preference pairs from candidate transcripts.")
    ap.add_argument(
        "--dir", default="data/dpo", help="dir with speech.jsonl and noise.jsonl; pairs are written here"
    )
    ap.add_argument(
        "--utterances",
        default="data/manifests/utterances.jsonl",
        help="utterance manifest with the gold transcripts",
    )
    args = ap.parse_args()
    dpo_dir = Path(args.dir)
    utts = {u["utt_id"]: u for u in read_jsonl(Path(args.utterances))}

    pairs = []
    for n in read_jsonl(dpo_dir / "noise.jsonl"):
        if normalize_text(n["hyp"]):  # any text at all on a noise-only clip is invented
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

    speech = read_jsonl(dpo_dir / "speech.jsonl")
    for s in speech:
        ref = utts[s["utt_id"]]["text"]
        extra_words = len(normalize_text(s["hyp"], s["lang"]).split()) - len(
            normalize_text(ref, s["lang"]).split()
        )
        cer = char_edits([ref], [s["hyp"]], s["lang"]).rate
        if cer > FIX_CER_ABOVE or extra_words >= FIX_EXTRA_WORDS:
            pairs.append(
                {
                    "pair_id": f"fix-{s['utt_id']}",
                    "type": "speech_fix",
                    "lang": s["lang"],
                    "audio": speech_audio(s),
                    "chosen": ref,
                    "rejected": s["hyp"],
                }
            )

    not_silent = sorted(speech, key=lambda s: derive_seed(0, "dpo-not-silent", s["utt_id"]))[:N_NOT_SILENT]
    for s in not_silent:
        pairs.append(
            {
                "pair_id": f"speak-{s['utt_id']}",
                "type": "speech_not_silent",
                "lang": s["lang"],
                "audio": speech_audio(s),
                "chosen": utts[s["utt_id"]]["text"],
                "rejected": "",
            }
        )

    # One seeded shuffle so pair types are interleaved in the file (the trainer batches in file order).
    rng = np.random.default_rng(0)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    path = dpo_dir / "pairs.jsonl"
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
    (dpo_dir / "pairs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
