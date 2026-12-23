"""Pack the audio referenced by the manifests into parquet shards, and read it back.

Each shard row holds one clip's encoded bytes. SLURP and Kathbath keep their original
FLAC bytes unchanged, so `source_digest` in the manifest still matches. ESC-50 WAVs
are re-encoded losslessly as 16-bit FLAC (decoded samples are identical) and carry a
separate `packed_digest`.

Writing: `pack(raw_dir, items, out_dir, prefix)` (see `scripts/pack_audio.py`).
Reading: `PackedStore(root).load_many(ids)` / `.load_noise_many(ids)` return the same
canonical arrays as decoding the raw files.
"""

from __future__ import annotations

import hashlib
import io
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from anr.audio import preprocess
from anr.data.esc50 import load_noise

PACK_VERSION = "pack-v1"
SHARD_BYTES = 400 << 20  # start a new shard after ~400 MiB of audio
SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("split", pa.string()),
        ("audio", pa.binary()),
        ("audio_format", pa.string()),
        ("packed_digest", pa.string()),
    ]
)


def _sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def wav_to_flac(path: Path) -> bytes:
    """Re-encode a WAV file as 16-bit FLAC, verifying that the samples round-trip exactly."""
    data, sr = sf.read(str(path), dtype="int16", always_2d=True)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="FLAC", subtype="PCM_16")
    out = buf.getvalue()
    check, _ = sf.read(io.BytesIO(out), dtype="int16", always_2d=True)
    if not np.array_equal(check, data):
        raise ValueError(f"lossless FLAC round trip failed for {path}")
    return out


def iter_encoded(raw_dir: Path, items: list[dict]) -> Iterator[tuple[dict, bytes, str]]:
    """Yield (item, encoded bytes, format) for manifest rows with 'id' and 'audio_relpath'.

    Plain files come first, in item order; parquet-embedded clips follow, grouped by shard
    so each shard is scanned once. Items missing from their shard are silently skipped;
    `pack` checks the count.
    """
    by_shard: dict[str, dict[str, dict]] = defaultdict(dict)
    for it in items:
        ref = it["audio_relpath"]
        if "#" in ref:
            shard, fname = ref.split("#", 1)
            by_shard[shard][fname] = it
        elif ref.endswith(".wav"):
            yield it, wav_to_flac(raw_dir / ref), "flac"
        else:
            yield it, (raw_dir / ref).read_bytes(), Path(ref).suffix.lstrip(".")
    for shard, wanted in by_shard.items():
        for batch in pq.ParquetFile(raw_dir / shard).iter_batches(
            batch_size=256, columns=["fname", "audio_filepath"]
        ):
            for row in batch.to_pylist():
                it = wanted.get(row["fname"])
                if it is not None:
                    yield it, row["audio_filepath"]["bytes"], Path(row["fname"]).suffix.lstrip(".")


def pack(raw_dir: Path, items: list[dict], out_dir: Path, prefix: str) -> list[dict]:
    """Write `<out_dir>/<prefix>-NNNNN.parquet` shards; returns one index row per clip.

    Original (non-WAV) bytes are checked against the item's `source_digest` when present.
    Raises ValueError on a digest mismatch or if any item could not be found.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    index, rows, size, n = [], [], 0, 0

    def flush() -> None:
        nonlocal rows, size, n
        if rows:
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_dir / f"{prefix}-{n:05d}.parquet")
            rows, size, n = [], 0, n + 1

    for it, data, fmt in iter_encoded(raw_dir, items):
        digest = _sha16(data)
        is_original = not it["audio_relpath"].endswith(".wav")  # WAVs were re-encoded, so no byte match
        if is_original and it.get("source_digest") and digest != it["source_digest"]:
            raise ValueError(f"source digest mismatch for {it['id']}")
        rows.append(
            {
                "id": it["id"],
                "source": it["source"],
                "split": it["split"],
                "audio": data,
                "audio_format": fmt,
                "packed_digest": digest,
            }
        )
        index.append({"id": it["id"], "shard": f"{prefix}-{n:05d}.parquet", "packed_digest": digest})
        size += len(data)
        if size >= SHARD_BYTES:
            flush()
    flush()
    if len(index) != len(items):
        raise ValueError(f"packed {len(index)} of {len(items)} clips")
    return index


class PackedStore:
    """Load canonical audio by id from a directory of packed shards (searched recursively)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._index: dict[str, Path] = {}
        for shard in sorted(self.root.rglob("*.parquet")):
            for clip_id in pq.read_table(shard, columns=["id"]).column("id").to_pylist():
                self._index[clip_id] = shard

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def __len__(self) -> int:
        return len(self._index)

    def _iter_bytes(self, ids: list[str]) -> Iterator[tuple[str, bytes]]:
        """Yield (id, encoded bytes), reading each shard once with a row filter."""
        missing = [i for i in ids if i not in self._index]
        if missing:
            raise KeyError(f"{len(missing)} ids not in packed audio under {self.root}, e.g. {missing[:3]}")
        by_shard: dict[Path, set[str]] = defaultdict(set)
        for i in ids:
            by_shard[self._index[i]].add(i)
        for shard, wanted in by_shard.items():
            t = pq.read_table(shard, columns=["id", "audio"], filters=[("id", "in", list(wanted))])
            yield from zip(t.column("id").to_pylist(), t.column("audio").to_pylist(), strict=True)

    def load_many(self, ids: list[str]) -> dict[str, np.ndarray]:
        """Canonical speech audio (mono, 16 kHz) by id."""
        out = {}
        for i, b in self._iter_bytes(ids):
            audio, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
            out[i] = preprocess(audio, sr)
        return out

    def load_noise_many(self, ids: list[str]) -> dict[str, np.ndarray]:
        """Trimmed canonical noise clips by id, using the same trimming as the manifests."""
        out = {}
        for i, b in self._iter_bytes(ids):
            clip, stats = load_noise(io.BytesIO(b))
            if clip is None:
                raise ValueError(f"noise {i} is rejected ({stats['reject_reason']}) but was requested")
            out[i] = clip
        return out
