"""Canonical audio preprocessing: decode -> mono float32 -> 16 kHz.

Every speech and noise clip goes through `load_audio` before mixing or inference,
so all checkpoints see identical samples. Bump PREPROCESS_VERSION whenever this
behaviour changes; it is part of every manifest row and cache key.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE = 16_000
PREPROCESS_VERSION = "pp-v1"  # mono = channel mean; soxr "HQ" resampling; float32 in [-1, 1]


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix (samples, channels) or (samples,) to (samples,) by averaging channels."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {audio.shape}")
    return audio


def resample(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Resample with soxr "HQ" quality; returns float32 (no copy when the rate already matches)."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    return soxr.resample(audio, orig_sr, target_sr, quality="HQ").astype(np.float32)


def preprocess(audio: np.ndarray, sr: int) -> np.ndarray:
    """Canonical form of an already-decoded clip."""
    return resample(to_mono(audio), sr)


def load_audio(path: str | Path) -> np.ndarray:
    """Decode a file into the canonical form (mono, 16 kHz, float32)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return preprocess(audio, sr)


def file_digest(path: str | Path, n_hex: int = 16) -> str:
    """Short SHA-256 of a file's bytes, used in manifests and cache keys."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n_hex]
