"""Transcribe the frozen SNR test grid with Whisper (optionally with a LoRA adapter) and score it.

Each grid row names a speech clip, a noise clip, a target SNR, a seed and a noise offset. The noisy mix is
rebuilt from those fields and its achieved SNR is checked against the value recorded in the manifest, so
every model is scored on exactly the same audio.

Usage:
  python scripts/eval_asr.py --grid data/manifests/grid_test.jsonl --audio artifacts/packed/data/audio \\
      --out artifacts/runs --run-name baseline [--adapter path] [--limit-utts 20]

Writes <out>/<run_id>/:
  predictions.jsonl  one row per grid row, appended block by block; rerun with --run-id to resume
  metrics.json/.csv  corpus WER/CER per source/language/SNR tier and per noise group (anr.scoring)
  run.json           model, decoding settings, input hashes, versions, device and timing
"""

from __future__ import annotations

import argparse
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
from anr.audio import SAMPLE_RATE
from anr.data.pack import PackedStore
from anr.mixing import mix_at_snr
from anr.scoring import write_metrics

# A replayed mix must reproduce the manifest's achieved SNR to within this tolerance (dB).
REPLAY_TOL_DB = 1e-3
# Grid fields copied into every prediction row, in output order.
GRID_FIELDS = (
    "grid_id",
    "utt_id",
    "split",
    "source",
    "lang",
    "snr_tier",
    "target_snr_db",
    "noise_id",
    "noise_group",
)
# Audio is loaded for this many batches at a time, so each block reads its clips from the shards once.
BATCHES_PER_BLOCK = 8


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file, or [] if it does not exist (a fresh run has no predictions yet)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def smoke_subset(grid: list[dict], n_utts: int) -> list[dict]:
    """Keep every grid row of the first `n_utts` utterances (by id) of each (source, language)."""
    keep: set[str] = set()
    seen: dict[tuple[str, str], int] = defaultdict(int)
    for g in sorted(grid, key=lambda g: g["utt_id"]):
        key = (g["source"], g["lang"])
        if g["utt_id"] not in keep and seen[key] < n_utts:
            keep.add(g["utt_id"])
            seen[key] += 1
    return [g for g in grid if g["utt_id"] in keep]


def replay_block(
    block: list[dict], utts: dict[str, dict], speech: dict[str, np.ndarray], noise: dict[str, np.ndarray]
) -> tuple[list[tuple[dict, np.ndarray]], list[dict]]:
    """Rebuild the noisy mixes for one block.

    Returns (ready, finished): `ready` pairs a partial record with its mix for transcription; `finished`
    holds final records for rows that cannot be scored (rejected in the manifest, or a replay mismatch).
    """
    ready, finished = [], []
    for g in block:
        rec = {k: g[k] for k in GRID_FIELDS}
        rec["ref"] = utts[g["utt_id"]]["text"]
        if g["status"] != "ok":
            finished.append({**rec, "status": "rejected_in_manifest", "hyp": None})
            continue
        mix, info = mix_at_snr(
            speech[g["utt_id"]],
            noise.get(g["noise_id"]),
            g["target_snr_db"],
            g["seed"],
            g.get("noise_offset"),
        )
        if (
            g["target_snr_db"] is not None
            and abs(info.achieved_snr_db - g["achieved_snr_db"]) > REPLAY_TOL_DB
        ):
            finished.append({**rec, "status": "replay_mismatch", "hyp": None})
            continue
        ready.append((rec, mix))
    return ready, finished


def transcribe_ready(
    asr: WhisperASR, ready: list[tuple[dict, np.ndarray]], lang: str, decoding: Decoding, batch_size: int
) -> list[dict]:
    """Transcribe the mixes in batches and return the completed prediction records."""
    records = []
    for i in range(0, len(ready), batch_size):
        batch = ready[i : i + batch_size]
        try:
            texts, secs = asr.transcribe([mix for _, mix in batch], lang, decoding)
        except ValueError as e:  # e.g. a clip longer than Whisper's 30 s window
            records += [{**rec, "status": "skipped", "reason": str(e), "hyp": None} for rec, _ in batch]
            continue
        for (rec, mix), text in zip(batch, texts, strict=True):
            records.append(
                {
                    **rec,
                    "status": "ok",
                    "hyp": text,
                    "audio_s": round(len(mix) / SAMPLE_RATE, 3),
                    "batch_seconds": round(secs, 4),
                    "batch_size": len(batch),
                }
            )
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--grid", required=True, help="SNR grid manifest (JSONL), e.g. data/manifests/grid_test.jsonl"
    )
    ap.add_argument(
        "--utterances", default="data/manifests/utterances.jsonl", help="utterance manifest with references"
    )
    ap.add_argument("--audio", required=True, help="directory of packed audio shards")
    ap.add_argument("--out", default="artifacts/runs", help="parent directory for the run directory")
    ap.add_argument("--run-name", required=True, help="prefix of the run id (a UTC timestamp is appended)")
    ap.add_argument("--run-id", help="use this exact run id; resumes from its predictions.jsonl if present")
    ap.add_argument("--adapter", help="Whisper LoRA adapter directory (default: the original model)")
    ap.add_argument("--batch-size", type=int, default=16, help="clips per generate() call")
    ap.add_argument("--limit-utts", type=int, help="smoke test: first N utterances per source and language")
    args = ap.parse_args()

    grid_path, utt_path = Path(args.grid), Path(args.utterances)
    for path in (grid_path, utt_path):
        if not path.is_file():
            raise SystemExit(f"manifest not found: {path}")
    if not Path(args.audio).is_dir():
        raise SystemExit(f"packed audio directory not found: {args.audio}")
    grid = read_jsonl(grid_path)
    utts = {u["utt_id"]: u for u in read_jsonl(utt_path)}
    if args.limit_utts:
        grid = smoke_subset(grid, args.limit_utts)

    run_id = args.run_id or datetime.now(UTC).strftime(f"{args.run_name}-%Y%m%dT%H%M%SZ")
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    done = {p["grid_id"] for p in read_jsonl(pred_path)}

    device, dtype, dev_info = pick_device_and_dtype()
    decoding = Decoding()
    run = {
        "run_id": run_id,
        "stage": "eval_asr",
        "status": "running",
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "adapter": args.adapter,
        "decoding": decoding.to_dict(),
        "language": "forced from manifest",
        "device": device,
        "dtype": str(dtype),
        "device_info": dev_info,
        "batch_size": args.batch_size,
        "inputs": {
            "grid": str(grid_path),
            "grid_sha16": sha16(grid_path),
            "utterances_sha16": sha16(utt_path),
        },
        "limit_utts": args.limit_utts,
        "n_grid_rows": len(grid),
        "resumed_rows": len(done),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "started_at": datetime.now(UTC).isoformat(),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))

    asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter)
    store = PackedStore(Path(args.audio))
    todo = [g for g in grid if g["grid_id"] not in done]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Whisper is told the language, so each batch holds one language. Within a language, rows are sorted by
    # length so batches need little padding.
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for g in todo:
        by_lang[g["lang"]].append(g)
    block_size = args.batch_size * BATCHES_PER_BLOCK
    t_start, n_done = time.time(), 0
    with pred_path.open("a", encoding="utf-8") as f:
        for lang, rows in sorted(by_lang.items()):
            rows.sort(key=lambda g: (g["n_samples"], g["grid_id"]))
            for i in range(0, len(rows), block_size):
                block = rows[i : i + block_size]
                speech = store.load_many(sorted({g["utt_id"] for g in block}))
                noise = store.load_noise_many(sorted({g["noise_id"] for g in block if g["noise_id"]}))
                ready, records = replay_block(block, utts, speech, noise)
                records += transcribe_ready(asr, ready, lang, decoding, args.batch_size)
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()  # a crash loses at most the current block
                n_done += len(block)
                rate = n_done / (time.time() - t_start)
                print(f"{lang}: {n_done}/{len(todo)} rows, {rate:.1f} rows/s", flush=True)

    preds = read_jsonl(pred_path)
    metrics, status_counts = write_metrics(preds, out, run_id)
    audio_s = sum(p.get("audio_s", 0) for p in preds if p["status"] == "ok")
    run.update(
        status="complete",
        finished_at=datetime.now(UTC).isoformat(),
        status_counts=dict(status_counts),
        wall_seconds=round(time.time() - t_start, 1),
        audio_seconds=round(audio_s, 1),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
    )
    (out / "run.json").write_text(json.dumps(run, indent=2))
    for m in metrics:
        if m["slice"] == "tier":
            print(
                f"{m['source']}/{m['lang']} {m['snr_tier']:>5}: "
                f"n={m['n']} WER={m['wer']:.3f} CER={m['cer']:.3f}"
            )


if __name__ == "__main__":
    main()
