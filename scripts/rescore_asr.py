"""Recompute metrics for an existing run from its saved predictions (no GPU needed).

Usage:
  python scripts/rescore_asr.py artifacts/runs/<run_id>

Use this after a scoring change (e.g. a new normalizer version); transcripts are not re-run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from anr.scoring import write_metrics


def main() -> None:
    run_dir = Path(sys.argv[1])
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").open(encoding="utf-8")]
    metrics, counts = write_metrics(preds, run_dir, run_dir.name)
    print("status:", counts)
    for m in metrics:
        if m["slice"] == "tier":
            print(
                f"{m['source']}/{m['lang']} {m['snr_tier']:>5}: n={m['n']} WER={m['wer']:.3f} CER={m['cer']:.3f}"
            )


if __name__ == "__main__":
    main()
