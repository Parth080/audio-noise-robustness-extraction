"""ESC-50 environmental sounds -> noise manifest rows.

- Splits follow ESC-50's folds, which keep clips cut from the same source recording
  together: folds 1-3 train, fold 4 devel, fold 5 test.
- A few source recordings (src_file) still span two folds; their clips are kept only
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

import numpy as np
import soundfile as sf

from anr.audio import SAMPLE_RATE, file_digest, resample, to_mono

NOISE_VERSION = "noise-v2"  # trim on source-rate samples, then resample
FOLD_SPLITS = {1: "train", 2: "train", 3: "train", 4: "devel", 5: "test"}
SILENCE_ABS = 1e-4
MIN_SPAN_S = 1.0
# ESC-50 target ids are grouped in blocks of 10 by major category.
GROUPS = ["animals", "natural_soundscapes", "human_non_speech", "interior_domestic", "exterior_urban"]


def trim_silence(x: np.ndarray, thresh: float = SILENCE_ABS) -> tuple[np.ndarray, int, int]:
    """Trim leading/trailing samples with |x| < thresh. Returns (trimmed, start, end)."""
    idx = np.flatnonzero(np.abs(x) >= thresh)
    if len(idx) == 0:
        return x[:0], 0, 0
    return x[idx[0] : idx[-1] + 1], int(idx[0]), int(idx[-1] + 1)


def load_noise(source) -> tuple[np.ndarray | None, dict]:
    """Noise file path or file-like -> (trimmed canonical clip, or None if rejected; stats)."""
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
    roots = sorted(raw_dir.glob("ESC-50-*"))
    if len(roots) != 1:
        raise FileNotFoundError(f"expected one ESC-50-* folder in {raw_dir}, found {roots}")
    return roots[0]


def load_rows(raw_dir: Path, with_audio_stats: bool = True) -> list[dict]:
    root = find_root(raw_dir)
    rows = []
    for m in csv.DictReader((root / "meta" / "esc50.csv").open()):
        fold, target = int(m["fold"]), int(m["target"])
        row = {
            "noise_id": Path(m["filename"]).stem,
            "source": "esc50",
            "audio_relpath": f"{root.name}/audio/{m['filename']}",
            "fold": fold,
            "split": FOLD_SPLITS[fold],
            "category": m["category"],
            "category_group": GROUPS[target // 10],
            "src_file": m["src_file"],
            "take": m["take"],
            "noise_version": NOISE_VERSION,
        }
        if with_audio_stats:
            path = root / "audio" / m["filename"]
            _, stats = load_noise(path)
            row.update(stats, source_digest=file_digest(path))
        rows.append(row)
    return mark_cross_split_sources(rows)


def mark_cross_split_sources(rows: list[dict]) -> list[dict]:
    order = {"train": 0, "devel": 1, "test": 2}
    first: dict[str, str] = {}
    for r in rows:
        cur = first.get(r["src_file"])
        if cur is None or order[r["split"]] < order[cur]:
            first[r["src_file"]] = r["split"]
    for r in rows:
        keep = first[r["src_file"]]
        if r["split"] != keep and r.get("status") != "rejected":
            r["status"] = "rejected"
            r["reject_reason"] = f"source recording {r['src_file']} also in {keep}"
    return rows
