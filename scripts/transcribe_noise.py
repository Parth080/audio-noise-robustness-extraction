"""Transcribe noise-only clips (no speech) with Whisper, forced to English.

These transcripts are the labelled "insufficient evidence" inputs for the extractor: no command is present,
so the correct extraction is an abstention. Whisper often invents text on noise ("Thank you.", "Bye."),
which is what the extractor must refuse.

Usage:
  python scripts/transcribe_noise.py --split train --audio artifacts/packed/data/audio \\
      --out artifacts/slu/noise_train.jsonl [--adapter path]

Writes one JSON line per accepted noise clip of the split, in noise-id order:
  {"noise_id", "split", "hyp", "adapter"}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anr.asr import Decoding, WhisperASR, pick_device_and_dtype
from anr.asr_config import MODEL, MODEL_REVISION
from anr.data.pack import PackedStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "devel", "test"], help="noise manifest split")
    ap.add_argument("--noise", default="data/manifests/noise.jsonl", help="noise manifest (JSONL)")
    ap.add_argument("--audio", required=True, help="directory of packed audio shards")
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--adapter", help="Whisper LoRA adapter directory (default: the original model)")
    ap.add_argument("--batch-size", type=int, default=16, help="clips per generate() call")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.noise).read_text(encoding="utf-8").splitlines()]
    ids = sorted(n["noise_id"] for n in rows if n["split"] == args.split and n["status"] == "ok")
    device, dtype, _ = pick_device_and_dtype()
    asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter)
    clips = PackedStore(Path(args.audio)).load_noise_many(ids)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_text = 0
    with out.open("w", encoding="utf-8") as f:
        for i in range(0, len(ids), args.batch_size):
            batch = ids[i : i + args.batch_size]
            texts, _ = asr.transcribe([clips[n] for n in batch], "en", Decoding())
            for nid, text in zip(batch, texts, strict=True):
                n_text += bool(text.strip())
                row = {"noise_id": nid, "split": args.split, "hyp": text, "adapter": args.adapter}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{args.split}: {len(ids)} noise-only clips, {n_text} produced non-empty text -> {out}")


if __name__ == "__main__":
    main()
