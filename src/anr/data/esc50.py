"""ESC-50 environmental sounds -> noise manifest rows.

- Splits follow ESC-50's folds, which keep clips cut from the same source recording
  together: folds 1-3 train, fold 4 devel, fold 5 test.
- A few source recordings (`src_file`) still span two folds; their clips are kept only
  in the earliest split (train < devel < test) and marked rejected elsewhere.
- Many short sound events are padded with digital silence up to 5 s. Leading and
  trailing near-silence is trimmed; clips with less than MIN_SPAN_S of sound left
  are rejected, and the reason is recorded rather than dropped silently.
- Trimming runs on the source-rate 16-bit samples, before resampling, so trim points
  (and therefore noise offsets) are identical on every platform.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf

from anr.audio import SAMPLE_RATE, file_digest, resample, to_mono
from anr.data.splits import SPLITS

NOISE_VERSION = "noise-v2"  # trim on source-rate samples, then resample
FOLD_SPLITS = {1: "train", 2: "train", 3: "train", 4: "devel", 5: "test"}
# About -80 dBFS (~3 LSB of 16-bit audio): padding and dither count as silence, real sound does not.
SILENCE_ABS = 1e-4
# Shortest sound span worth mixing; shorter events would be tiled many times under one utterance.
MIN_SPAN_S = 1.0
# ESC-50 target ids are grouped in blocks of 10 by major category.
GROUPS = ["animals", "natural_soundscapes", "human_non_speech", "interior_domestic", "exterior_urban"]
_SPLIT_ORDER = {split: i for i, split in enumerate(SPLITS)}  # train < devel < test


def trim_silence(x: np.ndarray, thresh: float = SILENCE_ABS) -> tuple[np.ndarray, int, int]:
    """Trim leading/trailing samples with |x| < thresh. Returns (trimmed, start, end)."""
    idx = np.flatnonzero(np.abs(x) >= thresh)
    if len(idx) == 0:
        return x[:0], 0, 0
    return x[idx[0] : idx[-1] + 1], int(idx[0]), int(idx[-1] + 1)


def load_noise(source: str | Path | BinaryIO) -> tuple[np.ndarray | None, dict]:
    """Decode, trim and resample one noise clip.

    `source` is a path or a binary file-like object (used for packed audio). Returns
    (canonical 16 kHz clip, or None if rejected; stats). `trim_start`/`trim_end` are in
    source-rate samples.
    """
    raw, sr = sf.read(source if hasattr(source, "read") else str(source), dtype="float32", always_2d=True)
    raw = to_mono(raw)
    trimmed, start, end = trim_silence(raw)
    stats = {
        "source_sample_rate": sr,
        "trim_start": start,
        "trim_end": end,
        "active_fraction": round(float((np.abs(trimmed) >= SILENCE_ABS).mean()), 4) if len(trimmed) else 0.0,
    }
    if len(trimmed) < MIN_SPAN_S * sr:
        return None, {
            **stats,
            "n_samples": 0,
            "duration_s": round(len(trimmed) / sr, 4),
            "status": "rejected",
            "reject_reason": f"sound span < {MIN_SPAN_S}s",
        }
    clip = resample(trimmed, sr)
    return clip, {
        **stats,
        "n_samples": len(clip),
        "duration_s": round(len(clip) / SAMPLE_RATE, 4),
        "status": "ok",
        "reject_reason": None,
    }


def find_root(raw_dir: Path) -> Path:
    """The single extracted `ESC-50-<commit>` folder inside `raw_dir`."""
    roots = sorted(raw_dir.glob("ESC-50-*"))
    if len(roots) != 1:
        raise FileNotFoundError(
            f"expected one ESC-50-* folder in {raw_dir}, found {roots} "
            "(run `python scripts/download_data.py esc50` first)"
        )
    return roots[0]


def load_rows(raw_dir: Path, with_audio_stats: bool = True) -> list[dict]:
    """One row per ESC-50 clip, with split, category and (optionally) trim stats and digest.

    `audio_relpath` is relative to `raw_dir`. Rejected clips stay in the list with
    `status="rejected"` and a `reject_reason`.
    """
    root = find_root(raw_dir)
    rows = []
    with (root / "meta" / "esc50.csv").open(encoding="utf-8", newline="") as f:
        for meta in csv.DictReader(f):
            fold, target = int(meta["fold"]), int(meta["target"])
            row = {
                "noise_id": Path(meta["filename"]).stem,
                "source": "esc50",
                "audio_relpath": f"{root.name}/audio/{meta['filename']}",
                "fold": fold,
                "split": FOLD_SPLITS[fold],
                "category": meta["category"],
                "category_group": GROUPS[target // 10],
                "src_file": meta["src_file"],
                "take": meta["take"],
                "noise_version": NOISE_VERSION,
            }
            if with_audio_stats:
                path = root / "audio" / meta["filename"]
                _, stats = load_noise(path)
                row.update(stats, source_digest=file_digest(path))
            rows.append(row)
    return mark_cross_split_sources(rows)


def mark_cross_split_sources(rows: list[dict]) -> list[dict]:
    """Reject clips whose source recording also occurs in an earlier split (in place; returns `rows`)."""
    first: dict[str, str] = {}
    for r in rows:
        cur = first.get(r["src_file"])
        if cur is None or _SPLIT_ORDER[r["split"]] < _SPLIT_ORDER[cur]:
            first[r["src_file"]] = r["split"]
    for r in rows:
        keep = first[r["src_file"]]
        if r["split"] != keep and r.get("status") != "rejected":
            r["status"] = "rejected"
            r["reject_reason"] = f"source recording {r['src_file']} also in {keep}"
    return rows
