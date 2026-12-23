"""Recompute metrics.json and metrics.csv for an ASR run from its saved predictions (no GPU needed).

Usage:
  python scripts/rescore_asr.py artifacts/runs/<run_id>

Use this after a scoring change (e.g. a new normalizer version); transcripts are not re-run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anr.scoring import write_metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="ASR run directory containing predictions.jsonl")
    args = ap.parse_args()

    pred_path = args.run_dir / "predictions.jsonl"
    if not pred_path.is_file():
        raise SystemExit(f"predictions.jsonl not found in {args.run_dir}")
    preds = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
    # The run directory name is the run id that eval_asr.py wrote into metrics.json.
    metrics, counts = write_metrics(preds, args.run_dir, args.run_dir.name)
    print("status:", counts)
    for m in metrics:
        if m["slice"] == "tier":
            print(
                f"{m['source']}/{m['lang']} {m['snr_tier']:>5}: "
                f"n={m['n']} WER={m['wer']:.3f} CER={m['cer']:.3f}"
            )


if __name__ == "__main__":
    main()
