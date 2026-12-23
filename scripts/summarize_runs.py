"""Print a JSON index of the given run directories (read-only).

Usage:
  python scripts/summarize_runs.py --run asr artifacts/runs/<asr run> --run slu artifacts/runs/<slu run>

For each directory, reports the run id, stage and status from run.json and embeds metrics.json if present.
A directory without run.json is listed with status "missing_run".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def index_run(project: str, directory: Path) -> dict:
    """Summary record for one run directory, labelled with `project`."""
    record = {"project": project, "artifact": directory.name, "status": "missing_run"}
    manifest = directory / "run.json"
    if not manifest.is_file():
        return record
    run = json.loads(manifest.read_text(encoding="utf-8"))
    record.update(
        run_id=run.get("run_id", directory.name), stage=run.get("stage"), status=run.get("status", "unknown")
    )
    metrics = directory / "metrics.json"
    record["metrics_status"] = "present" if metrics.is_file() else "missing"
    if metrics.is_file():
        record["metrics"] = json.loads(metrics.read_text(encoding="utf-8"))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=2,
        required=True,
        metavar=("PROJECT", "DIRECTORY"),
        help="a label and a run directory (repeatable)",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            {"runs": [index_run(project, Path(path)) for project, path in args.run]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
