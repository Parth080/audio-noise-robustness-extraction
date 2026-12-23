"""Select a DPO checkpoint using only the frozen development split.

Every complete checkpoint of a DPO run (plus the SFT adapter, as a reference point) is evaluated
on development speech (scripts/eval_asr.py, all languages and SNR levels) and on development
noise-only clips (scripts/transcribe_noise.py). Selection rule:
  - among checkpoints whose noise-only outputs contain no words at least `--minimum-noise-no-words`
    of the time, take the lowest macro CER;
  - if none meets that target, take the highest no-words rate (ties: lowest macro CER).
The SFT adapter is reported for comparison but is never selected.

Usage (from the repository root, since it runs scripts/eval_asr.py and scripts/transcribe_noise.py):
  python scripts/select_dpo_checkpoint.py --run-dir artifacts/runs/<dpo run id> \\
      --data-root <dir with data/> --sft-adapter <sft adapter dir> \\
      --limit-utts 40 --minimum-noise-no-words 0.9

Writes per-candidate outputs to <run-dir>/validation/, copies the selected adapter to
<run-dir>/adapter, and writes the scores and choice to <run-dir>/validation.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

N_DEV_SLICES = 15  # 3 languages x 5 SNR conditions (clean, 15, 10, 5, 0 dB)


def ckpt_step(name: str) -> int:
    """'ckpt-120' -> 120."""
    return int(name.removeprefix("ckpt-"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="DPO run directory")
    parser.add_argument("--data-root", type=Path, required=True, help="directory containing data/")
    parser.add_argument(
        "--sft-adapter", type=Path, required=True, help="SFT adapter, evaluated for comparison"
    )
    parser.add_argument(
        "--limit-utts", type=int, required=True, help="development utterances per language to evaluate"
    )
    parser.add_argument(
        "--minimum-noise-no-words",
        type=float,
        required=True,
        help="target fraction of noise-only clips with no words in the output",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="batch size for evaluation")
    args = parser.parse_args()

    root, data = args.run_dir, args.data_root / "data"
    # Adapters of earlier checkpoints may have been kept under candidates/ (adapter files directly);
    # local complete checkpoints hold theirs under ckpt-N/adapter.
    candidates = {p.name: p for p in (root / "candidates").glob("ckpt-*")}
    candidates.update({p.name: p / "adapter" for p in root.glob("ckpt-*") if (p / "COMPLETE").is_file()})
    if not candidates:
        parser.error("no complete checkpoints found")
    dev = root / "validation"
    dev.mkdir(exist_ok=True)

    scores = []
    to_evaluate = {
        "lora": args.sft_adapter,
        **dict(sorted(candidates.items(), key=lambda c: ckpt_step(c[0]))),
    }
    for name, adapter in to_evaluate.items():
        noise_out = dev / f"{name}-noise.jsonl"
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
                str(args.batch_size),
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
                str(noise_out),
                "--adapter",
                str(adapter),
                "--batch-size",
                str(args.batch_size),
            ],
            check=True,
        )
        with (dev / name / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["slice"] == "tier"]
        if len(rows) != N_DEV_SLICES:
            raise ValueError(
                f"{name}: expected {N_DEV_SLICES} language/SNR development slices, got {len(rows)}"
            )
        hypotheses = [json.loads(line)["hyp"] for line in noise_out.read_text(encoding="utf-8").splitlines()]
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
    shutil.copytree(candidates[selected["checkpoint"]], root / "adapter", dirs_exist_ok=True)
    (root / "adapter" / "README.md").unlink(missing_ok=True)  # PEFT's placeholder model card
    report = {
        "split": "devel",
        "speech_limit_utts_per_language": args.limit_utts,
        "minimum_noise_no_words": args.minimum_noise_no_words,
        "met_noise_target": bool(eligible),
        "candidates": scores,
        "selected": selected,
    }
    (root / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
