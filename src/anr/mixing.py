"""Deterministic speech + noise mixing at a target signal-to-noise ratio (SNR).

Policy (version MIX_VERSION):
- Inputs are canonical clips from `anr.audio` (mono float32, 16 kHz).
- Noise alignment: a noise segment the length of the speech starts at `offset`.
  If the noise is shorter than the speech it is repeated (wrapped) to fill it.
  The offset is drawn from a seed derived from (seed, utterance id, noise id),
  so the same utterance always gets the same noise, independent of run order.
- RMS window: speech RMS is measured over *active* frames only (25 ms frames whose
  energy is within ACTIVE_DB of the loudest frame), so leading/trailing silence does
  not inflate the effective noise level. Noise RMS is measured over the aligned
  segment. Clips shorter than one frame fall back to full-clip RMS.
- Scaling: noise *= (speech_rms / noise_rms) * 10 ** (-snr_db / 20).
- Clipping: if the mix peak exceeds PEAK_LIMIT, the same gain is applied to speech
  and noise, which preserves the SNR. The gain is recorded.
- Silent speech or noise (RMS below SILENCE_RMS) is rejected, not mixed.
- Clean tier (snr_db=None) returns the speech unchanged.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np

MIX_VERSION = "mix-v1"
SNR_GRID_VERSION = "snr-grid-v1"
SNR_GRID: tuple[float | None, ...] = (None, 15.0, 10.0, 5.0, 0.0)  # None = clean control

FRAME = 400  # 25 ms at 16 kHz
ACTIVE_DB = 40.0
SILENCE_RMS = 1e-5
PEAK_LIMIT = 0.99


class RejectedInput(ValueError):
    """Raised when a clip cannot be mixed reliably (e.g. silent)."""


@dataclass(frozen=True)
class MixInfo:
    target_snr_db: float | None
    achieved_snr_db: float | None
    noise_offset: int | None
    noise_repeated: bool
    noise_scale: float
    gain: float
    speech_rms: float
    noise_rms: float | None
    n_samples: int
    mix_version: str = MIX_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def derive_seed(seed: int, *keys: str) -> int:
    """Stable 63-bit seed from a base seed and string keys (order matters)."""
    h = hashlib.sha256(":".join([str(seed), *keys]).encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


def active_mask(speech: np.ndarray, frame: int = FRAME, active_db: float = ACTIVE_DB) -> np.ndarray | None:
    """Boolean per-sample mask of active frames, or None if the clip is shorter than a frame."""
    n_frames = len(speech) // frame
    if n_frames == 0:
        return None
    energy = (speech[: n_frames * frame].reshape(n_frames, frame).astype(np.float64) ** 2).mean(axis=1)
    peak = energy.max()
    if peak <= 0:
        return None
    active = energy >= peak * 10 ** (-active_db / 10)
    mask = np.zeros(len(speech), dtype=bool)
    mask[: n_frames * frame] = np.repeat(active, frame)
    return mask


def rms(x: np.ndarray, mask: np.ndarray | None = None) -> float:
    x = x.astype(np.float64)
    if mask is not None:
        x = x[mask]
    return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0


def align_noise(noise: np.ndarray, length: int, offset: int) -> tuple[np.ndarray, bool]:
    """Take `length` samples of noise starting at `offset`, wrapping around if needed."""
    if len(noise) == 0:
        raise RejectedInput("empty noise clip")
    idx = (offset + np.arange(length)) % len(noise)
    return noise[idx], length > len(noise)


def pick_offset(noise_len: int, speech_len: int, seed: int) -> int:
    """Seeded start position; any start is valid for short noise because it wraps."""
    span = noise_len - speech_len + 1 if noise_len >= speech_len else noise_len
    return int(np.random.default_rng(seed).integers(0, span))


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray | None,
    snr_db: float | None,
    seed: int,
    offset: int | None = None,
) -> tuple[np.ndarray, MixInfo]:
    """Mix `noise` into `speech` at `snr_db`. Returns (mixture, info)."""
    speech = np.asarray(speech, dtype=np.float32)
    if speech.ndim != 1 or len(speech) == 0:
        raise RejectedInput("speech must be a non-empty 1-D array")

    mask = active_mask(speech)
    s_rms = rms(speech, mask)
    if s_rms < SILENCE_RMS:
        raise RejectedInput(f"speech is silent (rms={s_rms:.2e})")

    if snr_db is None:
        return speech.copy(), MixInfo(None, None, None, False, 0.0, 1.0, s_rms, None, len(speech))

    if noise is None:
        raise RejectedInput("noise is required when snr_db is set")
    noise = np.asarray(noise, dtype=np.float32)
    if noise.ndim != 1 or len(noise) == 0:
        raise RejectedInput("noise must be a non-empty 1-D array")
    if offset is None:
        offset = pick_offset(len(noise), len(speech), seed)
    seg, repeated = align_noise(noise, len(speech), offset)
    n_rms = rms(seg)
    if n_rms < SILENCE_RMS:
        raise RejectedInput(f"noise segment is silent (rms={n_rms:.2e})")

    scale = (s_rms / n_rms) * 10 ** (-snr_db / 20)
    scaled = seg.astype(np.float64) * scale
    mix = speech.astype(np.float64) + scaled
    peak = float(np.abs(mix).max())
    gain = PEAK_LIMIT / peak if peak > PEAK_LIMIT else 1.0
    s_out, n_out = speech.astype(np.float64) * gain, scaled * gain
    mix = (s_out + n_out).astype(np.float32)

    achieved = 20 * np.log10(rms(s_out, mask) / rms(n_out))
    info = MixInfo(
        float(snr_db),
        float(achieved),
        int(offset),
        repeated,
        float(scale),
        float(gain),
        s_rms,
        n_rms,
        len(speech),
    )
    return mix, info
