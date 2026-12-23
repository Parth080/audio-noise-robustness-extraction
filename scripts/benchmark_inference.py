"""Smoke-benchmark the file inference CLI (`python -m anr.inference`) on recordings built from test clips.

Up to 20 SLURP test utterances with at least five words are sampled evenly by id and joined with 1/3 s
pauses into four WAV fixtures:
  short-whole     the first 4 clips, in 30 s windows without overlap
  short-chunked   the same 4 clips, decoded in 7 s windows with 2 s overlap (tests window stitching)
  long-chunked    all selected clips (> 30 s, longer than Whisper's window), in 15 s windows
  single-command  one clip, also run through the extractor when --extractor is given

Each fixture runs the CLI in a fresh process, so timings include model loading. The report holds the CLI's
JSON output plus WER/CER against the joined reference text.

Usage:
  python scripts/benchmark_inference.py --audio artifacts/packed/data/audio --out artifacts/inference.json \\
      [--adapter path/to/adapter] [--extractor path/to/extractor/adapter]

Exits with status 2 if any fixture did not complete.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from anr.audio import SAMPLE_RATE
from anr.data.pack import PackedStore
from anr.metrics import char_edits, word_edits

N_CLIPS = 20
MIN_WORDS = 5
# Stop adding clips past 34 s; the long fixture must exceed Whisper's 30 s window to need chunking.
TARGET_SECONDS, MIN_LONG_SECONDS = 34, 30
CLI_TIMEOUT_S = 300
# (fixture, number of clips or None for all, window seconds, overlap seconds)
FIXTURES = (
    ("short-whole", 4, 30, 0),
    ("short-chunked", 4, 7, 2),
    ("long-chunked", None, 15, 2),
    ("single-command", 1, 25, 2),
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--audio", type=Path, required=True, help="directory of packed audio shards")
    parser.add_argument(
        "--utterances",
        type=Path,
        default=Path("data/manifests/utterances.jsonl"),
        help="utterance manifest (JSONL)",
    )
    parser.add_argument("--adapter", type=Path, help="local Whisper LoRA adapter directory")
    parser.add_argument(
        "--extractor", type=Path, help="local English extractor adapter for the single-command check"
    )
    parser.add_argument("--out", type=Path, required=True, help="output JSON report path")
    args = parser.parse_args()

    utterances = [json.loads(line) for line in args.utterances.read_text(encoding="utf-8").splitlines()]
    eligible = sorted(
        (
            u
            for u in utterances
            if u["split"] == "test" and u["source"] == "slurp" and len(u["text"].split()) >= MIN_WORDS
        ),
        key=lambda u: u["utt_id"],
    )
    sampled = eligible[:: max(1, len(eligible) // N_CLIPS)][:N_CLIPS]
    store = PackedStore(args.audio)
    samples = store.load_many([u["utt_id"] for u in sampled])
    pause = np.zeros(SAMPLE_RATE // 3, dtype=np.float32)
    selected = []
    sample_count = 0
    for u in sampled:
        selected.append(u)
        sample_count += len(samples[u["utt_id"]]) + len(pause)
        if sample_count > TARGET_SECONDS * SAMPLE_RATE:
            break
    if sample_count <= MIN_LONG_SECONDS * SAMPLE_RATE:
        raise ValueError("not enough eligible test clips to make a recording longer than 30 seconds")

    reports = []
    with tempfile.TemporaryDirectory(prefix="anr-inference-") as directory:
        for label, n_clips, chunk, overlap in FIXTURES:
            clips = selected[:n_clips]
            path = Path(directory) / f"{label}.wav"
            pieces = [np.concatenate([samples[u["utt_id"]], pause]) for u in clips]
            sf.write(path, np.concatenate(pieces), SAMPLE_RATE, subtype="FLOAT")
            cmd = [
                sys.executable,
                "-m",
                "anr.inference",
                str(path),
                "--lang",
                "en",
                "--chunk-seconds",
                str(chunk),
                "--overlap-seconds",
                str(overlap),
            ]
            if args.adapter:
                cmd += ["--adapter", str(args.adapter)]
            if args.extractor and label == "single-command":
                cmd += ["--extractor", str(args.extractor)]
            child = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=CLI_TIMEOUT_S)
            # The CLI prints its JSON result last and exits 2 for an incomplete (partial) result.
            if not child.stdout or child.returncode not in (0, 2):
                raise RuntimeError(f"{label} inference failed ({child.returncode}): {child.stderr[-1800:]}")
            result = json.loads(child.stdout.splitlines()[-1])
            reference = " ".join(u["text"] for u in clips)
            result.update(
                fixture=label,
                utterance_ids=[u["utt_id"] for u in clips],
                cer=char_edits([reference], [result["transcript"]], "en").to_dict(),
                wer=word_edits([reference], [result["transcript"]], "en").to_dict(),
            )
            reports.append(result)
            print(
                f"{label}: {result['status']}, {result['audio_seconds']:.1f} s, "
                f"{len(result['chunks'])} chunks, CER {result['cer']['rate']:.1%}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "fixtures": reports,
                # Adapters live at adapters/<run_id>/adapter, so the parent name identifies the run
                # without recording a local path.
                "adapter": args.adapter.parent.name if args.adapter else None,
                "extractor": bool(args.extractor),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if any(record["status"] != "complete" for record in reports):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
