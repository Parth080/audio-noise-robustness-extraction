"""Report Modal spend for this project's app only (the workspace is shared with other projects).

Usage:
  MODAL_PROFILE=parth-abhang python scripts/modal_spend.py [--for "this month"]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import defaultdict

APP_NAME = "audio-noise-robustness-extraction"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--for", dest="period", default="this month")
    args = ap.parse_args()
    if os.environ.get("MODAL_PROFILE") != "parth-abhang":
        raise SystemExit("set MODAL_PROFILE=parth-abhang")
    out = subprocess.run(["modal", "billing", "report", "--for", args.period, "--json", "--show-resources"],
                         capture_output=True, text=True, check=True).stdout
    rows = [r for r in json.loads(out[out.index("["):]) if r.get("description") == APP_NAME]
    by_day: dict[str, float] = defaultdict(float)
    by_resource: dict[str, float] = defaultdict(float)
    for r in rows:
        by_day[r["interval_start"][:10]] += float(r["cost"])
        by_resource[r.get("resource", "total")] += float(r["cost"])
    total = sum(by_day.values())
    for day, cost in sorted(by_day.items()):
        print(f"{day}  ${cost:.4f}")
    if by_resource:
        print("by resource:", {k: round(v, 4) for k, v in sorted(by_resource.items())})
    print(f"total for {APP_NAME} ({args.period}): ${total:.4f}")


if __name__ == "__main__":
    main()
