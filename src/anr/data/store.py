"""Resolve manifest audio references to canonical audio arrays.

Reference formats:
- "<relpath>"            a file under the corpus raw directory (SLURP flac, ESC-50 wav)
- "<parquet>#<fname>"    an audio blob inside a parquet shard (Kathbath)
"""

from __future__ import annotations

import io
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from anr.audio import load_audio, preprocess


def load_many(raw_dir: Path, refs: list[str]) -> dict[str, np.ndarray]:
    """Decode every reference once, grouping parquet lookups by shard."""
    out: dict[str, np.ndarray] = {}
    by_shard: dict[str, set[str]] = defaultdict(set)
    for ref in refs:
        if "#" in ref:
            shard, fname = ref.split("#", 1)
            by_shard[shard].add(fname)
        else:
            out[ref] = load_audio(raw_dir / ref)
    for shard, wanted in by_shard.items():
        pf = pq.ParquetFile(raw_dir / shard)
        for batch in pf.iter_batches(batch_size=256, columns=["fname", "audio_filepath"]):
            for row in batch.to_pylist():
                if row["fname"] in wanted:
                    audio, sr = sf.read(
                        io.BytesIO(row["audio_filepath"]["bytes"]), dtype="float32", always_2d=True
                    )
                    out[f"{shard}#{row['fname']}"] = preprocess(audio, sr)
    missing = [r for r in refs if r not in out]
    if missing:
        raise FileNotFoundError(f"{len(missing)} audio refs not found, e.g. {missing[:3]}")
    return out
