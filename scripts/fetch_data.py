"""Download the project's data files (manifests, noise-only transcripts, DPO pairs) from the HF repo.

Code lives on GitHub; data, results and models live on Hugging Face. Run this once after cloning:

    HF_TOKEN=... python scripts/fetch_data.py            # manifests + slu + dpo into ./data
    python scripts/fetch_data.py --audio                 # also the packed audio shards (large)
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

HF_REPO = "Parth0124/audio-noise-robustness-extraction"
GROUPS = ("data/manifests/*", "data/slu/*", "data/dpo/*")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=".", help="directory that will receive data/ (default: repo root)")
    ap.add_argument("--revision", default="main", help="HF repo revision (branch, tag or commit) to pin")
    ap.add_argument("--audio", action="store_true", help="also download data/audio (packed shards)")
    args = ap.parse_args()

    patterns = list(GROUPS) + (["data/audio/**"] if args.audio else [])
    root = Path(
        snapshot_download(HF_REPO, revision=args.revision, allow_patterns=patterns, local_dir=args.dest)
    )
    files = sorted(p for p in (root / "data").rglob("*") if p.is_file() and ".cache" not in p.parts)
    if not any(p.parent.name == "manifests" for p in files):
        raise SystemExit(f"no manifests downloaded from {HF_REPO}@{args.revision}")
    print(f"{len(files)} data files in {root / 'data'} (from {HF_REPO}@{args.revision})")


if __name__ == "__main__":
    main()
