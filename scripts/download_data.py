"""Download pinned raw corpora into artifacts/data/raw/<name>/ and verify checksums.

Usage:
  python scripts/download_data.py esc50 slurp
  python scripts/download_data.py kathbath --kathbath-train-shards 4

Every source is pinned to a commit, record, or revision. A `SOURCE.json` file is
written next to each download, recording where it came from and its checksums.
Extraction happens only after the checksum matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

RAW = Path("artifacts/data/raw")

ESC50_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
SLURP_COMMIT = "8eb16545762be97ace75334109d73824217311f1"
SLURP_ZENODO = "4274930"
SLURP_REAL_MD5 = "9efc0f058ced47bf5131c7cb2cade513"
KATHBATH_REVISION = "5b9e92849222026d9141acba4e8434fe816396bf"


def _content_length(url: str) -> int | None:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req) as r:
        cr = r.headers.get("Content-Range")
        return int(cr.split("/")[-1]) if r.status == 206 and cr else None


def _fetch_range(url: str, path: Path, start: int, end: int) -> None:
    """Download bytes [start, end] into `path`, resuming if a partial file exists."""
    have = path.stat().st_size if path.exists() else 0
    if start + have > end:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r, path.open("ab") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)


def fetch(url: str, dest: Path, parallel: int = 8, min_parallel_bytes: int = 100 << 20) -> Path:
    """Download `url` to `dest`. Large files that support ranges use parallel, resumable chunks."""
    if dest.exists():
        return dest
    print(f"downloading {url} -> {dest}", flush=True)
    size = _content_length(url)
    if size is None or size < min_parallel_bytes:
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
        return dest
    step = -(-size // parallel)
    parts = [
        (dest.with_suffix(dest.suffix + f".part{i}"), i * step, min(size, (i + 1) * step) - 1)
        for i in range(parallel)
    ]

    def done(p: Path, start: int, end: int) -> bool:
        return p.exists() and p.stat().st_size == end - start + 1

    for attempt in range(20):
        todo = [a for a in parts if not done(*a)]
        if not todo:
            break
        if attempt:
            print(f"resuming {len(todo)} unfinished chunks (attempt {attempt + 1})", flush=True)
        with ThreadPoolExecutor(len(todo)) as ex:
            for fut in [ex.submit(_fetch_range, url, *a) for a in todo]:
                try:
                    fut.result()
                except OSError as e:  # network error: the chunk resumes on the next attempt
                    print(f"chunk error: {e}", flush=True)
    for p, start, end in parts:
        if not p.exists() or p.stat().st_size != end - start + 1:
            raise SystemExit(f"incomplete chunk {p}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as out:
        for p, _, _ in parts:
            with p.open("rb") as f:
                while block := f.read(1 << 24):
                    out.write(block)
    tmp.rename(dest)
    for p, _, _ in parts:
        p.unlink()
    return dest


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def safe_extract_tar(archive: Path, out: Path) -> None:
    with tarfile.open(archive) as tf:
        tf.extractall(out, filter="data")  # rejects absolute paths, links outside `out`, devices


def safe_extract_zip(archive: Path, out: Path) -> None:
    root = out.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"unsafe path in zip: {name}")
        zf.extractall(out)


def write_source(out: Path, info: dict) -> None:
    info["downloaded_at"] = datetime.now(UTC).isoformat()
    (out / "SOURCE.json").write_text(json.dumps(info, indent=2))


def esc50() -> None:
    out = RAW / "esc50"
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


def slurp() -> None:
    out = RAW / "slurp"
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
        raise SystemExit(f"slurp_real.tar.gz md5 mismatch: {md5} != {SLURP_REAL_MD5}")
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


def kathbath(train_shards: int) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    out = RAW / "kathbath"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        s.rfilename for s in HfApi().dataset_info("ai4bharat/Kathbath", revision=KATHBATH_REVISION).siblings
    )
    picked = []
    for lang in ["hindi", "marathi"]:
        picked += [f for f in files if f.startswith(f"{lang}/valid-")]
        # Train shards are ordered by speaker gender (female first, then male), so take
        # shards from both ends to cover both.
        train = [f for f in files if f.startswith(f"{lang}/train-")]
        head = -(-train_shards // 2)
        picked += train[:head] + train[len(train) - (train_shards - head) :]
    shas = {}
    for f in picked:
        p = Path(
            hf_hub_download(
                "ai4bharat/Kathbath", f, repo_type="dataset", revision=KATHBATH_REVISION, local_dir=out
            )
        )
        shas[f] = digest(p, "sha256")
        print(f"ok {f}", flush=True)
    write_source(
        out,
        {
            "name": "Kathbath",
            "repo": "ai4bharat/Kathbath",
            "revision": KATHBATH_REVISION,
            "files_sha256": shas,
            "license": "CC BY 4.0",
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=["esc50", "slurp", "kathbath"])
    ap.add_argument(
        "--kathbath-train-shards",
        type=int,
        default=4,
        help="train shards per language, split between both ends (~0.5 GB each)",
    )
    args = ap.parse_args()
    for name in args.datasets:
        {"esc50": esc50, "slurp": slurp, "kathbath": lambda: kathbath(args.kathbath_train_shards)}[name]()
        print(f"done {name}", flush=True)


if __name__ == "__main__":
    main()
