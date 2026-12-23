"""Select a DPO checkpoint using only the frozen development split."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--limit-utts", type=int, required=True)
    parser.add_argument("--minimum-noise-no-words", type=float, required=True)
    args = parser.parse_args()

    root, data = args.run_dir, args.data_root / "data"
    candidates = {p.name: p for p in (root / "candidates").glob("ckpt-*")}
    candidates.update({p.name: p / "adapter" for p in root.glob("ckpt-*") if (p / "COMPLETE").is_file()})
    if not candidates:
        parser.error("no complete checkpoints found")
    dev = root / "validation"
    dev.mkdir(exist_ok=True)
    scores = []
    for name, adapter in {
        "lora": args.sft_adapter,
        **dict(sorted(candidates.items(), key=lambda item: int(item[0][5:]))),
    }.items():
        noise = dev / f"{name}-noise.jsonl"
        subprocess.run(
            [
                sys.executable,
                "scripts/eval_asr.py",
                "--grid",
                str(data / "manifests/grid_devel.jsonl"),
                "--utterances",
                str(data / "manifests/utterances.jsonl"),
                "--audio",
                str(data / "audio"),
                "--out",
                str(dev),
                "--run-name",
                name,
                "--run-id",
                name,
                "--adapter",
                str(adapter),
                "--limit-utts",
                str(args.limit_utts),
                "--batch-size",
                "32",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/transcribe_noise.py",
                "--split",
                "devel",
                "--noise",
                str(data / "manifests/noise.jsonl"),
                "--audio",
                str(data / "audio"),
                "--out",
                str(noise),
                "--adapter",
                str(adapter),
                "--batch-size",
                "32",
            ],
            check=True,
        )
        with (dev / name / "metrics.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["slice"] == "tier"]
        if len(rows) != 15:
            raise ValueError(f"{name}: expected all language/SNR development slices, got {len(rows)}")
        hypotheses = [json.loads(line)["hyp"] for line in noise.read_text().splitlines()]
        no_words = sum(not any(c.isalnum() for c in hyp) for hyp in hypotheses)
        scores.append(
            {
                "checkpoint": name,
                "macro_cer": sum(float(r["cer"]) for r in rows) / len(rows),
                "no_words": no_words,
                "noise_total": len(hypotheses),
                "noise_no_words_rate": no_words / len(hypotheses),
            }
        )

    ranked = [s for s in scores if s["checkpoint"] != "lora"]
    eligible = [s for s in ranked if s["noise_no_words_rate"] >= args.minimum_noise_no_words]
    if eligible:
        selected = min(eligible, key=lambda s: (s["macro_cer"], -s["noise_no_words_rate"]))
    else:
        selected = min(ranked, key=lambda s: (-s["noise_no_words_rate"], s["macro_cer"]))
    adapter = candidates[selected["checkpoint"]]
    shutil.copytree(adapter, root / "adapter", dirs_exist_ok=True)
    (root / "adapter" / "README.md").unlink(missing_ok=True)
    report = {
        "split": "devel",
        "speech_limit_utts_per_language": args.limit_utts,
        "minimum_noise_no_words": args.minimum_noise_no_words,
        "met_noise_target": bool(eligible),
        "candidates": scores,
        "selected": selected,
    }
    (root / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
