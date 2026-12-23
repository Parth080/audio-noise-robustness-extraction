"""Download the pinned raw corpora into <raw-dir>/<name>/ (default artifacts/data/raw).

You only need this to rebuild the manifests from the original sources. To reuse the
frozen manifests and packed audio instead, run `scripts/fetch_data.py`.

Sources (each pinned to a commit, record or revision):
  esc50     ESC-50 noise clips from GitHub (karolpiczak/ESC-50). Public, no account needed.
            Under 1 GB extracted, plus the zip archive.
  slurp     SLURP annotations from GitHub (pswietojanski/slurp) and the recorded audio
            (slurp_real.tar.gz, 3.9 GB) from Zenodo record 4274930. Public. About 8 GB
            while the archive is kept next to the extracted audio.
  kathbath  Kathbath Hindi and Marathi parquet shards from the Hugging Face dataset
            ai4bharat/Kathbath. GATED: log in to huggingface.co, accept the dataset's terms at
            https://huggingface.co/datasets/ai4bharat/Kathbath, then provide a read token via
            the HF_TOKEN environment variable (or `hf auth login`). Shards are 0.25-0.5 GB each;
            the default selection (all valid shards + 4 train shards per language) is about 4-5 GB.

Plan for about 15 GB of disk for all three with the defaults, and about 30 GB free if you
also build and pack the audio.

Full rebuild, in order:
  python scripts/download_data.py esc50 slurp kathbath     # this script
  python scripts/build_manifests.py --config configs/data.yaml
  python scripts/pack_audio.py                             # optional: packed shards for training/eval

Usage:
  python scripts/download_data.py esc50 slurp
  HF_TOKEN=hf_... python scripts/download_data.py kathbath --kathbath-train-shards 4

A `SOURCE.json` file is written next to each download, recording where it came from and
the SHA-256 of what was downloaded. The SLURP audio archive is checked against its
published MD5 before extraction. Files that already exist are not downloaded again, and
large downloads resume after interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_RAW = "artifacts/data/raw"  # configs/data.yaml `raw_dir` expects this location

ESC50_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
SLURP_COMMIT = "8eb16545762be97ace75334109d73824217311f1"
SLURP_ZENODO = "4274930"
SLURP_REAL_MD5 = "9efc0f058ced47bf5131c7cb2cade513"  # published on the Zenodo record
KATHBATH_REPO = "ai4bharat/Kathbath"
KATHBATH_REVISION = "5b9e92849222026d9141acba4e8434fe816396bf"
TIMEOUT_S = 120


def _content_length(url: str) -> int | None:
    """Size of `url` if the server supports range requests, else None."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        content_range = r.headers.get("Content-Range")
        return int(content_range.split("/")[-1]) if r.status == 206 and content_range else None


def _fetch_range(url: str, path: Path, start: int, end: int) -> None:
    """Download bytes [start, end] into `path`, resuming if a partial file exists."""
    have = path.stat().st_size if path.exists() else 0
    if start + have > end:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, path.open("ab") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)


def fetch(url: str, dest: Path, parallel: int = 8, min_parallel_bytes: int = 100 << 20) -> Path:
    """Download `url` to `dest` unless it exists.

    Files of at least `min_parallel_bytes` whose server supports range requests are
    fetched as `parallel` chunks that resume after a network error or a rerun.
    """
    if dest.exists():
        return dest
    print(f"downloading {url} -> {dest}", flush=True)
    size = _content_length(url)
    if size is None or size < min_parallel_bytes:
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.rename(dest)
        return dest
    step = -(-size // parallel)  # ceil division
    parts = [
        (dest.with_suffix(dest.suffix + f".part{i}"), i * step, min(size, (i + 1) * step) - 1)
        for i in range(parallel)
    ]

    def done(p: Path, start: int, end: int) -> bool:
        return p.exists() and p.stat().st_size == end - start + 1

    for attempt in range(20):
        pending = [a for a in parts if not done(*a)]
        if not pending:
            break
        if attempt:
            print(f"resuming {len(pending)} unfinished chunks (attempt {attempt + 1})", flush=True)
        with ThreadPoolExecutor(len(pending)) as ex:
            for fut in [ex.submit(_fetch_range, url, *a) for a in pending]:
                try:
                    fut.result()
                except OSError as e:  # network error: the chunk resumes on the next attempt
                    print(f"chunk error: {e}", flush=True)
    for p, start, end in parts:
        if not done(p, start, end):
            raise SystemExit(f"incomplete chunk {p} after 20 attempts; rerun to resume")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as out:
        for p, _, _ in parts:
            with p.open("rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
    tmp.rename(dest)
    for p, _, _ in parts:
        p.unlink()
    return dest


def digest(path: Path, algo: str) -> str:
    """Hex digest of a file with any hashlib algorithm."""
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def safe_extract_tar(archive: Path, out: Path) -> None:
    with tarfile.open(archive) as tf:
        tf.extractall(out, filter="data")  # rejects absolute paths, links outside `out`, devices


def safe_extract_zip(archive: Path, out: Path) -> None:
    """Extract a zip, refusing any member that would land outside `out`."""
    root = out.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in zip: {name}")
        zf.extractall(out)


def write_source(out: Path, info: dict) -> None:
    """Write provenance (plus download time) to `<out>/SOURCE.json`; build_manifests reads it."""
    info["downloaded_at"] = datetime.now(UTC).isoformat()
    (out / "SOURCE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def esc50(raw: Path) -> None:
    out = raw / "esc50"
    out.mkdir(parents=True, exist_ok=True)
    archive = fetch(f"https://codeload.github.com/karolpiczak/ESC-50/zip/{ESC50_COMMIT}", out / "esc50.zip")
    sha = digest(archive, "sha256")
    if not (out / f"ESC-50-{ESC50_COMMIT}").exists():
        safe_extract_zip(archive, out)
    write_source(
        out,
        {
            "name": "ESC-50",
            "url": "https://github.com/karolpiczak/ESC-50",
            "commit": ESC50_COMMIT,
            "archive_sha256": sha,
            "license": "CC BY-NC 3.0 (ESC-10 subset: CC BY)",
        },
    )


def slurp(raw: Path) -> None:
    out = raw / "slurp"
    out.mkdir(parents=True, exist_ok=True)
    texts = {}
    # metadata.json maps each recording to its speaker (usrid); needed for speaker-disjoint splits.
    for name in ["train.jsonl", "devel.jsonl", "test.jsonl", "metadata.json"]:
        p = fetch(
            f"https://raw.githubusercontent.com/pswietojanski/slurp/{SLURP_COMMIT}/dataset/slurp/{name}",
            out / name,
        )
        texts[name] = digest(p, "sha256")
    archive = fetch(
        f"https://zenodo.org/api/records/{SLURP_ZENODO}/files/slurp_real.tar.gz/content",
        out / "slurp_real.tar.gz",
    )
    md5 = digest(archive, "md5")
    if md5 != SLURP_REAL_MD5:
        raise SystemExit(
            f"slurp_real.tar.gz md5 mismatch: {md5} != {SLURP_REAL_MD5}; delete {archive} and rerun"
        )
    if not (out / "slurp_real").exists():
        safe_extract_tar(archive, out)
    write_source(
        out,
        {
            "name": "SLURP",
            "text_repo": "https://github.com/pswietojanski/slurp",
            "text_commit": SLURP_COMMIT,
            "text_sha256": texts,
            "audio": f"https://zenodo.org/records/{SLURP_ZENODO}",
            "audio_md5": md5,
            "license": "audio CC BY-NC 4.0; text annotations CC BY 4.0",
        },
    )


def kathbath(raw: Path, train_shards: int) -> None:
    """Download all valid shards and `train_shards` train shards per language.

    Uses the token in HF_TOKEN (or a saved `hf auth login`); the dataset is gated.
    """
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    out = raw / "kathbath"
    out.mkdir(parents=True, exist_ok=True)
    # Listing the files can succeed without access; downloads fail until the terms are accepted.
    try:
        info = HfApi().dataset_info(KATHBATH_REPO, revision=KATHBATH_REVISION)
        files = sorted(s.rfilename for s in info.siblings)
        picked = []
        for lang in ["hindi", "marathi"]:
            picked += [f for f in files if f.startswith(f"{lang}/valid-")]
            # Train shards are ordered by speaker gender (female first, then male), so take
            # shards from both ends to cover both.
            train = [f for f in files if f.startswith(f"{lang}/train-")]
            head = -(-train_shards // 2)  # ceil: the extra shard of an odd count comes from the start
            picked += train[:head] + train[len(train) - (train_shards - head) :]
        shas = {}
        for f in picked:
            p = Path(
                hf_hub_download(
                    KATHBATH_REPO, f, repo_type="dataset", revision=KATHBATH_REVISION, local_dir=out
                )
            )
            shas[f] = digest(p, "sha256")
            print(f"ok {f}", flush=True)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise SystemExit(
            f"cannot access {KATHBATH_REPO} ({type(e).__name__}). It is gated: accept its terms at "
            f"https://huggingface.co/datasets/{KATHBATH_REPO}, then set HF_TOKEN to a read token "
            "(or run `hf auth login`) and rerun."
        ) from e
    write_source(
        out,
        {
            "name": "Kathbath",
            "repo": KATHBATH_REPO,
            "revision": KATHBATH_REVISION,
            "files_sha256": shas,
            "license": "CC BY 4.0",
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", choices=["esc50", "slurp", "kathbath"], help="corpora to download")
    ap.add_argument(
        "--kathbath-train-shards",
        type=int,
        default=4,
        help="Kathbath train shards per language, taken from both ends of the list (default: 4)",
    )
    ap.add_argument(
        "--raw-dir",
        default=DEFAULT_RAW,
        help=f"download root; must match raw_dir in configs/data.yaml (default: {DEFAULT_RAW})",
    )
    args = ap.parse_args()
    if args.kathbath_train_shards < 0:
        raise SystemExit("--kathbath-train-shards must be >= 0")
    raw = Path(args.raw_dir)
    for name in args.datasets:
        if name == "esc50":
            esc50(raw)
        elif name == "slurp":
            slurp(raw)
        else:
            kathbath(raw, args.kathbath_train_shards)
        print(f"done {name}", flush=True)


if __name__ == "__main__":
    main()
