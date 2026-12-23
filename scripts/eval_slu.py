"""Score the frozen intent/slot extractor on transcripts: gold text (oracle) or an ASR run's outputs.

Usage:
  # oracle-transcript control: gold SLURP test transcripts + noise-only transcripts
  python scripts/eval_slu.py --adapter <extractor adapter> --transcripts oracle \\
      --noise data/slu/noise_test.jsonl --out artifacts/runs --run-name slu-oracle
  # pipeline: an ASR evaluation run's English predictions at every SNR tier
  python scripts/eval_slu.py --adapter <extractor adapter> --transcripts artifacts/runs/<asr run> \\
      --noise data/slu/noise_test.jsonl --out artifacts/runs --run-name slu-on-baseline

Items:
  - command:    SLURP test utterances (speech present). Abstaining here is a false refusal.
  - noise_only: ESC-50 test-fold clips with no speech, transcribed by the same ASR model
                (scripts/transcribe_noise.py). Abstaining is correct.

Writes <out>/<run_id>/: predictions.jsonl (one row per item with the raw output and its scores),
metrics.json (overall, per SNR tier and per kind) and run.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers
import yaml

from anr.asr import pick_device_and_dtype
from anr.metrics import METRICS_VERSION, reference_extraction, score_extractions
from anr.slu import PROMPT_VERSION, IntentExtractor, clip_transcript


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_items(transcripts: str, noise_path: Path, utts: dict[str, dict]) -> list[dict]:
    """Command items (oracle text or English ASR hypotheses) followed by the noise-only items."""
    items = []
    if transcripts == "oracle":
        # Several SLURP recordings share one sentence; the oracle text is scored once per sentence.
        seen = set()
        for u in sorted(utts.values(), key=lambda u: u["utt_id"]):
            if u["source"] == "slurp" and u["split"] == "test" and u["sentence_id"] not in seen:
                seen.add(u["sentence_id"])
                items.append(
                    {
                        "id": u["sentence_id"],
                        "kind": "command",
                        "snr_tier": "oracle",
                        "noise_group": None,
                        "transcript": u["text"],
                        "utt_id": u["utt_id"],
                    }
                )
    else:
        for p in read_jsonl(Path(transcripts) / "predictions.jsonl"):
            if p["lang"] == "en" and p["status"] == "ok":
                items.append(
                    {
                        "id": p["grid_id"],
                        "kind": "command",
                        "snr_tier": p["snr_tier"],
                        "noise_group": p["noise_group"],
                        "transcript": p["hyp"],
                        "utt_id": p["utt_id"],
                    }
                )
    for n in read_jsonl(noise_path):
        items.append(
            {
                "id": f"noise-{n['noise_id']}",
                "kind": "noise_only",
                "snr_tier": "noise_only",
                "noise_group": None,
                "transcript": n["hyp"],
                "utt_id": None,
            }
        )
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--adapter", required=True, help="extractor LoRA adapter dir (with its training run.json beside it)"
    )
    ap.add_argument("--transcripts", required=True, help="'oracle' or an ASR eval run dir")
    ap.add_argument("--noise", required=True, help="noise-only transcripts (JSONL) from the same ASR model")
    ap.add_argument(
        "--utterances", default="data/manifests/utterances.jsonl", help="utterance manifest with gold labels"
    )
    ap.add_argument(
        "--config",
        default="configs/train_slu.yaml",
        help="extractor training config (base model and revision)",
    )
    ap.add_argument("--out", default="artifacts/runs", help="parent directory for the run directory")
    ap.add_argument("--run-name", required=True, help="prefix of the run id (a UTC timestamp is appended)")
    ap.add_argument("--batch-size", type=int, default=32, help="prompts per generate() call")
    ap.add_argument("--limit", type=int, help="smoke test: score only the first N items")
    args = ap.parse_args()

    if args.transcripts != "oracle" and not (Path(args.transcripts) / "predictions.jsonl").is_file():
        raise SystemExit(
            f"--transcripts must be 'oracle' or an ASR run dir with predictions.jsonl: {args.transcripts}"
        )
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    utts = {u["utt_id"]: u for u in read_jsonl(Path(args.utterances))}
    # Intents seen in training; score_extractions counts predicted intents outside this set.
    known = {u["intent"] for u in utts.values() if u["source"] == "slurp" and u["split"] == "train"}
    items = load_items(args.transcripts, Path(args.noise), utts)
    if args.limit:
        items = items[: args.limit]

    device, dtype, _ = pick_device_and_dtype()
    model = IntentExtractor(cfg["model"], cfg["model_revision"], args.adapter, device, dtype)

    run_id = datetime.now(UTC).strftime(f"{args.run_name}-%Y%m%dT%H%M%SZ")
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    transcripts = [it["transcript"] for it in items]
    answers = model.generate(
        transcripts,
        args.batch_size,
        lambda done, total: print(f"{done}/{total} unique transcripts", flush=True),
    )
    outputs = {it["id"]: answer for it, answer in zip(items, answers, strict=True)}

    refs = []
    for it in items:
        if it["kind"] == "noise_only":
            refs.append(reference_extraction(None, []))
        else:
            u = utts[it["utt_id"]]
            refs.append(reference_extraction(u["intent"], u["slots"], lang="en"))
    _, recs = score_extractions(refs, [outputs[it["id"]] for it in items], known_intents=known, lang="en")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for it, r in zip(items, recs, strict=True):
            f.write(json.dumps({**it, "output": outputs[it["id"]], **r}, ensure_ascii=False) + "\n")

    # Corpus scores per SNR tier, per item kind and overall.
    groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[f"tier={it['snr_tier']}"].append(i)
        groups[f"kind={it['kind']}"].append(i)
    groups["all"] = list(range(len(items)))
    slices = {}
    for name, idx in sorted(groups.items()):
        s, _ = score_extractions(
            [refs[i] for i in idx], [outputs[items[i]["id"]] for i in idx], known_intents=known, lang="en"
        )
        slices[name] = s.summary()
    (out / "metrics.json").write_text(
        json.dumps({"run_id": run_id, "metric_version": METRICS_VERSION, "slices": slices}, indent=2)
    )
    run = {
        "run_id": run_id,
        "stage": "eval_slu",
        "status": "complete",
        "extractor_adapter": args.adapter,
        "extractor_model": cfg["model"],
        "extractor_revision": cfg["model_revision"],
        "prompt_version": PROMPT_VERSION,
        "transcripts": args.transcripts,
        "noise_transcripts": args.noise,
        "n_items": len(items),
        "n_unique_transcripts": len({clip_transcript(t) for t in transcripts}),
        "adapter_merged": True,
        # Recorded for provenance; the values are fixed inside IntentExtractor.generate.
        "decoding": {"do_sample": False, "max_new_tokens": 128},
        "device": device,
        "dtype": str(dtype),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "wall_seconds": round(time.time() - t0, 1),
        "finished_at": datetime.now(UTC).isoformat(),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    for name in sorted(slices):
        m = slices[name]
        print(
            f"{name:22s} n={m['n']:5d} intent_acc={m['intent_accuracy']} slot_f1={m['slot_f1']} "
            f"schema={m['schema_pass_rate']:.3f} abstain_ok={m['abstention_rate_unintelligible']} "
            f"false_refusal={m['false_refusal_rate']}"
        )


if __name__ == "__main__":
    main()
