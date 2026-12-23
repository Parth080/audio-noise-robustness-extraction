"""Print a read-only index of explicitly supplied benchmark run directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def index_run(project: str, directory: Path) -> dict:
    record = {"project": project, "artifact": directory.name, "status": "missing_run"}
    manifest = directory / "run.json"
    if not manifest.is_file():
        return record
    run = json.loads(manifest.read_text())
    record.update(
        run_id=run.get("run_id", directory.name), stage=run.get("stage"), status=run.get("status", "unknown")
    )
    metrics = directory / "metrics.json"
    record["metrics_status"] = "present" if metrics.is_file() else "missing"
    if metrics.is_file():
        record["metrics"] = json.loads(metrics.read_text())
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs=2, required=True, metavar=("PROJECT", "DIRECTORY"))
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
