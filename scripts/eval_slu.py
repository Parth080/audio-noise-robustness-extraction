"""Score the frozen extractor on transcripts: oracle (gold text) or an ASR run's outputs.

Usage:
  # oracle-transcript control: gold SLURP test transcripts + noise-only transcripts
  python scripts/eval_slu.py --adapter <extractor adapter> --transcripts oracle \\
      --noise data/slu/noise_test.jsonl --out artifacts/runs --run-name slu-oracle
  # pipeline: an ASR evaluation run's English predictions at every SNR tier
  python scripts/eval_slu.py --adapter <extractor adapter> --transcripts artifacts/runs/<asr run> \\
      --noise data/slu/noise_test.jsonl --out artifacts/runs --run-name slu-on-baseline

Items:
  - command:    SLURP test utterances (speech present). Abstaining here is a false refusal.
  - noise_only: ESC-50 test-fold clips with no speech, transcribed by the same ASR model.
                Abstaining is correct.
Writes predictions.jsonl, metrics.json (overall and per SNR tier / kind) and run.json.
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

from anr.metrics import METRICS_VERSION, reference_extraction, score_extractions
from anr.slu import PROMPT_VERSION, clip_transcript, messages


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def load_items(args, utts: dict[str, dict]) -> list[dict]:
    items = []
    if args.transcripts == "oracle":
        seen = set()
        for u in sorted(utts.values(), key=lambda u: u["utt_id"]):
            if u["source"] == "slurp" and u["split"] == "test" and u["sentence_id"] not in seen:
                seen.add(u["sentence_id"])
                items.append({"id": u["sentence_id"], "kind": "command", "snr_tier": "oracle", "noise_group": None,
                              "transcript": u["text"], "utt_id": u["utt_id"]})
    else:
        for p in read_jsonl(Path(args.transcripts) / "predictions.jsonl"):
            if p["lang"] == "en" and p["status"] == "ok":
                items.append({"id": p["grid_id"], "kind": "command", "snr_tier": p["snr_tier"],
                              "noise_group": p["noise_group"], "transcript": p["hyp"], "utt_id": p["utt_id"]})
    for n in read_jsonl(Path(args.noise)):
        items.append({"id": f"noise-{n['noise_id']}", "kind": "noise_only", "snr_tier": "noise_only",
                      "noise_group": None, "transcript": n["hyp"], "utt_id": None})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="extractor LoRA adapter dir (with its training run.json beside it)")
    ap.add_argument("--transcripts", required=True, help="'oracle' or an ASR eval run dir")
    ap.add_argument("--noise", required=True, help="noise-only transcripts from the same ASR model")
    ap.add_argument("--utterances", default="data/manifests/utterances.jsonl")
    ap.add_argument("--config", default="configs/train_slu.yaml")
    ap.add_argument("--out", default="artifacts/runs")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    utts = {u["utt_id"]: u for u in read_jsonl(Path(args.utterances))}
    known = {u["intent"] for u in utts.values() if u["source"] == "slurp" and u["split"] == "train"}
    items = load_items(args, utts)
    if args.limit:
        items = items[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["model_revision"], padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["model_revision"], dtype=dtype)
    # Merge the adapter into the base weights for faster generation. Every condition is scored with the
    # same merged model, so comparisons between transcript sources are unaffected.
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload().to(device).eval()

    run_id = datetime.now(UTC).strftime(f"{args.run_name}-%Y%m%dT%H%M%SZ")
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Greedy decoding is deterministic per prompt, so each distinct transcript is generated once.
    unique = sorted({clip_transcript(it["transcript"]) for it in items}, key=len)  # similar lengths per batch
    answers: dict[str, str] = {}
    for i in range(0, len(unique), args.batch_size):
        batch = unique[i : i + args.batch_size]
        prompts = [tok.apply_chat_template(messages(t), add_generation_prompt=True, tokenize=False) for t in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
        for t, g in zip(batch, gen[:, enc["input_ids"].shape[1] :], strict=True):
            answers[t] = tok.decode(g, skip_special_tokens=True)
        print(f"{min(i + args.batch_size, len(unique))}/{len(unique)} unique transcripts", flush=True)
    outputs = {it["id"]: answers[clip_transcript(it["transcript"])] for it in items}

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

    groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[f"tier={it['snr_tier']}"].append(i)
        groups[f"kind={it['kind']}"].append(i)
    groups["all"] = list(range(len(items)))
    slices = {}
    for name, idx in sorted(groups.items()):
        s, _ = score_extractions([refs[i] for i in idx], [outputs[items[i]["id"]] for i in idx], known_intents=known,
                                 lang="en")
        slices[name] = s.summary()
    (out / "metrics.json").write_text(json.dumps({"run_id": run_id, "metric_version": METRICS_VERSION,
                                                  "slices": slices}, indent=2))
    run = {"run_id": run_id, "stage": "eval_slu", "status": "complete", "extractor_adapter": args.adapter,
           "extractor_model": cfg["model"], "extractor_revision": cfg["model_revision"], "prompt_version": PROMPT_VERSION,
           "transcripts": args.transcripts, "noise_transcripts": args.noise, "n_items": len(items),
           "n_unique_transcripts": len(answers), "adapter_merged": True,
           "decoding": {"do_sample": False, "max_new_tokens": 128}, "device": device, "dtype": str(dtype),
           "versions": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__},
           "command": " ".join([Path(sys.executable).name, *sys.argv]), "wall_seconds": round(time.time() - t0, 1),
           "finished_at": datetime.now(UTC).isoformat()}
    (out / "run.json").write_text(json.dumps(run, indent=2))
    for name in sorted(slices):
        m = slices[name]
        print(f"{name:22s} n={m['n']:5d} intent_acc={m['intent_accuracy']} slot_f1={m['slot_f1']} "
              f"schema={m['schema_pass_rate']:.3f} abstain_ok={m['abstention_rate_unintelligible']} "
              f"false_refusal={m['false_refusal_rate']}")


if __name__ == "__main__":
    main()
