"""SNR mixing: achieved SNR, determinism, noise alignment, clipping and rejection."""

import numpy as np
import pytest

from anr.audio import preprocess, to_mono
from anr.mixing import (
    FRAME,
    PEAK_LIMIT,
    SNR_GRID,
    RejectedInput,
    active_mask,
    align_noise,
    derive_seed,
    mix_at_snr,
    pick_offset,
    rms,
)

SR = 16_000


def tone(seconds: float, freq: float = 220.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def white(seconds: float, seed: int = 0, amp: float = 0.1) -> np.ndarray:
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


def measured_snr(speech: np.ndarray, mix: np.ndarray, gain: float) -> float:
    """Recompute SNR from the float32 output, independent of the function's own report."""
    s = speech.astype(np.float64) * gain
    n = mix.astype(np.float64) - s
    return 20 * np.log10(rms(s, active_mask(speech)) / rms(n))


def test_clean_tier_is_identity():
    speech = tone(1.0)
    mix, info = mix_at_snr(speech, white(2.0), None, seed=1)
    assert np.array_equal(mix, speech)
    assert info.target_snr_db is None and info.gain == 1.0


def test_canonical_preprocessing_is_identity_for_canonical_input():
    speech = tone(1.0)
    assert np.array_equal(preprocess(speech, SR), speech)


@pytest.mark.parametrize("snr", [s for s in SNR_GRID if s is not None])
def test_achieved_snr_matches_target(snr):
    speech, noise = tone(2.0), white(5.0)
    mix, info = mix_at_snr(speech, noise, snr, seed=7)
    assert abs(info.achieved_snr_db - snr) < 1e-6
    assert abs(measured_snr(speech, mix, info.gain) - snr) < 0.05
    assert len(mix) == len(speech) and mix.dtype == np.float32


def test_same_seed_same_output_and_keys_change_offset():
    speech, noise = tone(1.0), white(10.0)
    a, ia = mix_at_snr(speech, noise, 5.0, seed=derive_seed(0, "utt1", "noiseA"))
    b, ib = mix_at_snr(speech, noise, 5.0, seed=derive_seed(0, "utt1", "noiseA"))
    _, ic = mix_at_snr(speech, noise, 5.0, seed=derive_seed(0, "utt2", "noiseA"))
    assert np.array_equal(a, b) and ia == ib
    assert ia.noise_offset != ic.noise_offset


def test_derive_seed_is_stable_across_processes():
    # Fixed value guards against accidental changes to the derivation (e.g. using hash()).
    assert derive_seed(0, "utt1", "noiseA") == derive_seed(0, "utt1", "noiseA")
    assert derive_seed(0, "a", "b") != derive_seed(0, "b", "a")
    assert derive_seed(1234, "x") == 4602884293761393962  # pinned from mix-v1


def test_noise_shorter_than_speech_is_repeated():
    speech, noise = tone(3.0), white(0.5)
    mix, info = mix_at_snr(speech, noise, 10.0, seed=3)
    assert info.noise_repeated and len(mix) == len(speech)
    assert abs(measured_snr(speech, mix, info.gain) - 10.0) < 0.05


def test_long_noise_segment_never_wraps():
    noise = np.arange(1000, dtype=np.float32)
    for seed in range(200):
        offset = pick_offset(len(noise), 600, seed)
        segment, repeated = align_noise(noise, 600, offset)
        assert not repeated and np.array_equal(segment, noise[offset : offset + 600])


def test_clipping_applies_one_gain_and_keeps_snr():
    speech, noise = tone(1.0, amp=0.95), white(2.0, amp=0.5)
    mix, info = mix_at_snr(speech, noise, 0.0, seed=4)
    assert info.gain < 1.0
    assert np.abs(mix).max() <= PEAK_LIMIT + 1e-6
    assert abs(measured_snr(speech, mix, info.gain) - 0.0) < 0.05


def test_silent_speech_is_rejected():
    with pytest.raises(RejectedInput):
        mix_at_snr(np.zeros(SR, dtype=np.float32), white(1.0), 5.0, seed=0)


def test_silent_noise_is_rejected():
    with pytest.raises(RejectedInput):
        mix_at_snr(tone(1.0), np.zeros(2 * SR, dtype=np.float32), 5.0, seed=0)


def test_empty_inputs_are_rejected():
    with pytest.raises(RejectedInput):
        mix_at_snr(np.zeros(0, dtype=np.float32), white(1.0), 5.0, seed=0)
    with pytest.raises(RejectedInput):
        mix_at_snr(tone(1.0), np.zeros(0, dtype=np.float32), 5.0, seed=0)


def test_input_shorter_than_one_frame_uses_full_rms():
    speech = tone(FRAME / 2 / SR)
    assert active_mask(speech) is None
    _, info = mix_at_snr(speech, white(1.0), 5.0, seed=0)
    assert abs(info.achieved_snr_db - 5.0) < 1e-6


def test_leading_silence_does_not_change_speech_level():
    speech = tone(1.0)
    padded = np.concatenate([np.zeros(SR, dtype=np.float32), speech])
    _, a = mix_at_snr(speech, white(5.0), 5.0, seed=0)
    _, b = mix_at_snr(padded, white(5.0), 5.0, seed=0)
    assert abs(a.speech_rms - b.speech_rms) / a.speech_rms < 0.01


def test_stereo_downmix_is_channel_mean():
    left, right = tone(0.1), tone(0.1, freq=440)
    assert np.allclose(to_mono(np.stack([left, right], axis=1)), (left + right) / 2)
