"""Measure the file CLI on a paired short recording and a longer synthetic recording."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True, help="packed audio directory")
    parser.add_argument("--utterances", type=Path, default=Path("data/manifests/utterances.jsonl"))
    parser.add_argument("--adapter", type=Path, help="local Whisper adapter")
    parser.add_argument("--extractor", type=Path, help="local English extractor for the single-command check")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    utterances = [json.loads(line) for line in args.utterances.read_text().splitlines()]
    eligible = sorted(
        (
            u
            for u in utterances
            if u["split"] == "test" and u["source"] == "slurp" and len(u["text"].split()) >= 5
        ),
        key=lambda u: u["utt_id"],
    )
    sampled = eligible[:: max(1, len(eligible) // 20)][:20]
    store = PackedStore(args.audio)
    samples = store.load_many([u["utt_id"] for u in sampled])
    pause = np.zeros(SAMPLE_RATE // 3, dtype=np.float32)
    selected = []
    sample_count = 0
    for u in sampled:
        selected.append(u)
        sample_count += len(samples[u["utt_id"]]) + len(pause)
        if sample_count > 34 * SAMPLE_RATE:
            break
    if sample_count <= 30 * SAMPLE_RATE:
        raise ValueError("not enough eligible test clips to make a recording longer than 30 seconds")

    reports = []
    with tempfile.TemporaryDirectory(prefix="anr-inference-") as directory:
        for label, clips, chunk, overlap in (
            ("short-whole", selected[:4], 30, 0),
            ("short-chunked", selected[:4], 7, 2),
            ("long-chunked", selected, 15, 2),
            ("single-command", selected[:1], 25, 2),
        ):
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
            child = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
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
                "adapter": args.adapter.parent.name if args.adapter else None,
                "extractor": bool(args.extractor),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    if any(record["status"] != "complete" for record in reports):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
