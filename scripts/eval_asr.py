"""Transcribe the frozen SNR grid and score it.

Usage:
  python scripts/eval_asr.py --grid data/manifests/grid_test.jsonl --audio artifacts/packed/data/audio \\
      --out artifacts/runs --run-name baseline [--adapter path] [--limit-utts 20]

Writes <out>/<run_id>/: predictions.jsonl (one row per grid item, appended as it goes so
an interrupted run can resume), metrics.json and metrics.csv (per source/lang/SNR tier and
per noise group), and run.json. Each noisy mix is rebuilt from the manifest and its
achieved SNR is checked against the recorded value.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import transformers

from anr.asr import Decoding, WhisperASR, pick_device_and_dtype
from anr.asr_config import MODEL, MODEL_REVISION
from anr.data.pack import PackedStore
from anr.metrics import METRICS_VERSION, NORM_VERSION, char_edits, normalize_text, word_edits
from anr.mixing import mix_at_snr

REPLAY_TOL_DB = 1e-3


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open(encoding="utf-8")] if p.exists() else []


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def aggregate(preds: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for p in preds:
        if p["status"] != "ok":
            continue
        groups[("tier", p["source"], p["lang"], p["snr_tier"], "all")].append(p)
        if p["noise_group"]:
            groups[("noise_group", p["source"], p["lang"], p["snr_tier"], p["noise_group"])].append(p)
    rows = []
    for (kind, source, lang, tier, ng), ps in sorted(groups.items()):
        refs, hyps = [p["ref"] for p in ps], [p["hyp"] for p in ps]
        w, c = word_edits(refs, hyps), char_edits(refs, hyps)
        rows.append({"slice": kind, "source": source, "lang": lang, "snr_tier": tier, "noise_group": ng,
                     "n": len(ps), "wer": w.rate, "cer": c.rate,
                     "word_S": w.substitutions, "word_D": w.deletions, "word_I": w.insertions, "ref_words": w.ref_len,
                     "char_S": c.substitutions, "char_D": c.deletions, "char_I": c.insertions, "ref_chars": c.ref_len,
                     "empty_hyp": sum(not normalize_text(p["hyp"]) for p in ps),
                     "metric_version": METRICS_VERSION, "norm_version": NORM_VERSION})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--utterances", default="data/manifests/utterances.jsonl")
    ap.add_argument("--audio", required=True, help="directory of packed audio shards")
    ap.add_argument("--out", default="artifacts/runs")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--run-id", help="resume this run id")
    ap.add_argument("--adapter")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit-utts", type=int, help="smoke test: first N utterances per source and language")
    args = ap.parse_args()

    grid_path, utt_path = Path(args.grid), Path(args.utterances)
    grid = [g for g in read_jsonl(grid_path)]
    utts = {u["utt_id"]: u for u in read_jsonl(utt_path)}
    if args.limit_utts:  # smoke test: first N utterances per (source, language)
        keep, seen = set(), defaultdict(int)
        for g in sorted(grid, key=lambda g: g["utt_id"]):
            key = (g["source"], g["lang"])
            if g["utt_id"] not in keep and seen[key] < args.limit_utts:
                keep.add(g["utt_id"])
                seen[key] += 1
        grid = [g for g in grid if g["utt_id"] in keep]

    run_id = args.run_id or datetime.now(UTC).strftime(f"{args.run_name}-%Y%m%dT%H%M%SZ")
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    done = {p["grid_id"] for p in read_jsonl(pred_path)}

    device, dtype, dev_info = pick_device_and_dtype()
    decoding = Decoding()
    run = {
        "run_id": run_id, "stage": "eval_asr", "status": "running", "model": MODEL, "model_revision": MODEL_REVISION,
        "adapter": args.adapter, "decoding": decoding.to_dict(), "language": "forced from manifest",
        "device": device, "dtype": str(dtype), "device_info": dev_info, "batch_size": args.batch_size,
        "inputs": {"grid": str(grid_path), "grid_sha16": sha16(grid_path), "utterances_sha16": sha16(utt_path)},
        "limit_utts": args.limit_utts, "n_grid_rows": len(grid), "resumed_rows": len(done),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "numpy": np.__version__},
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "started_at": datetime.now(UTC).isoformat(),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))

    asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter)
    store = PackedStore(Path(args.audio))
    todo = [g for g in grid if g["grid_id"] not in done]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Process utterance by utterance block so each clean clip and noise clip is decoded once.
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for g in todo:
        by_lang[g["lang"]].append(g)
    t_start, n_done = time.time(), 0
    with pred_path.open("a", encoding="utf-8") as f:
        for lang, rows in sorted(by_lang.items()):
            rows.sort(key=lambda g: (g["n_samples"], g["grid_id"]))
            for i in range(0, len(rows), args.batch_size * 8):
                block = rows[i : i + args.batch_size * 8]
                speech = store.load_many(sorted({g["utt_id"] for g in block}))
                noise = store.load_noise_many(sorted({g["noise_id"] for g in block if g["noise_id"]}))
                ready, records = [], []
                for g in block:
                    rec = {k: g[k] for k in ("grid_id", "utt_id", "split", "source", "lang", "snr_tier",
                                             "target_snr_db", "noise_id", "noise_group")}
                    rec["ref"] = utts[g["utt_id"]]["text"]
                    if g["status"] != "ok":
                        records.append({**rec, "status": "rejected_in_manifest", "hyp": None})
                        continue
                    x = speech[g["utt_id"]]
                    mix, info = mix_at_snr(x, noise.get(g["noise_id"]), g["target_snr_db"], g["seed"],
                                           g.get("noise_offset"))
                    if g["target_snr_db"] is not None and abs(info.achieved_snr_db - g["achieved_snr_db"]) > REPLAY_TOL_DB:
                        records.append({**rec, "status": "replay_mismatch", "hyp": None})
                        continue
                    ready.append((rec, mix))
                for j in range(0, len(ready), args.batch_size):
                    batch = ready[j : j + args.batch_size]
                    try:
                        texts, secs = asr.transcribe([m for _, m in batch], lang, decoding)
                    except ValueError as e:
                        records += [{**r, "status": "skipped", "reason": str(e), "hyp": None} for r, _ in batch]
                        continue
                    for (r, m), t in zip(batch, texts, strict=True):
                        records.append({**r, "status": "ok", "hyp": t, "audio_s": round(len(m) / 16000, 3),
                                        "batch_seconds": round(secs, 4), "batch_size": len(batch)})
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                n_done += len(block)
                rate = n_done / (time.time() - t_start)
                print(f"{lang}: {n_done}/{len(todo)} rows, {rate:.1f} rows/s", flush=True)

    preds = read_jsonl(pred_path)
    metrics = aggregate(preds)
    with (out / "metrics.csv").open("w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    status_counts = defaultdict(int)
    for p in preds:
        status_counts[p["status"]] += 1
    (out / "metrics.json").write_text(json.dumps({"run_id": run_id, "status_counts": status_counts,
                                                  "slices": metrics}, indent=2, ensure_ascii=False))
    audio_s = sum(p.get("audio_s", 0) for p in preds if p["status"] == "ok")
    run.update(status="complete", finished_at=datetime.now(UTC).isoformat(), status_counts=dict(status_counts),
               wall_seconds=round(time.time() - t_start, 1), audio_seconds=round(audio_s, 1),
               peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None)
    (out / "run.json").write_text(json.dumps(run, indent=2))
    for m in metrics:
        if m["slice"] == "tier":
            print(f"{m['source']}/{m['lang']} {m['snr_tier']:>5}: n={m['n']} WER={m['wer']:.3f} CER={m['cer']:.3f}")


if __name__ == "__main__":
    main()
