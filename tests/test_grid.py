"""ESC-50 trimming and split rules, Kathbath splits, and the frozen SNR evaluation grid."""

import numpy as np
import pytest
import soundfile as sf

from anr.data import kathbath
from anr.data.esc50 import MIN_SPAN_S, load_noise, mark_cross_split_sources, trim_silence
from anr.data.grid import build_grid, select_utterances
from anr.data.splits import assert_disjoint
from anr.mixing import SNR_GRID, mix_at_snr

SR = 16_000
rng = np.random.default_rng(0)


def noise_clip(seconds, pad=0.0):
    core = (0.1 * rng.standard_normal(int(seconds * SR))).astype(np.float32)
    z = np.zeros(int(pad * SR), dtype=np.float32)
    return np.concatenate([z, core, z])


# ------------------------------------------------------------ ESC-50


def test_trim_silence_removes_padding_only():
    x = noise_clip(2.0, pad=1.0)
    t, start, end = trim_silence(x)
    assert start == SR and end == 3 * SR and len(t) == 2 * SR


def test_load_noise_trims_at_source_rate_and_rejects_short_span(tmp_path):
    src_sr = 44_100

    def clip_at(seconds, pad):
        core = (0.1 * rng.standard_normal(int(seconds * src_sr))).astype(np.float32)
        z = np.zeros(int(pad * src_sr), dtype=np.float32)
        return np.concatenate([z, core, z])

    short, ok = tmp_path / "short.wav", tmp_path / "ok.wav"
    sf.write(short, clip_at(MIN_SPAN_S / 2, pad=2.0), src_sr, subtype="PCM_16")
    sf.write(ok, clip_at(2.0, pad=1.0), src_sr, subtype="PCM_16")
    clip, stats = load_noise(short)
    assert clip is None and stats["status"] == "rejected"
    clip, stats = load_noise(ok)
    assert stats["status"] == "ok" and stats["source_sample_rate"] == src_sr
    assert stats["trim_start"] == src_sr  # trim point counted in source samples
    assert abs(len(clip) - 2.0 * SR) <= 1  # then resampled to 16 kHz


def test_cross_split_source_recordings_are_rejected_outside_first_split():
    rows = [
        {"src_file": "a", "split": "devel", "status": "ok"},
        {"src_file": "a", "split": "test", "status": "ok"},
        {"src_file": "b", "split": "test", "status": "ok"},
    ]
    out = mark_cross_split_sources(rows)
    assert [r["status"] for r in out] == ["ok", "rejected", "ok"]
    assert_disjoint([r for r in out if r["status"] == "ok"], ["src_file"])


# ------------------------------------------------------------ Kathbath


def _kb_row(spk, official, text, i):
    return {
        "task": "asr",
        "lang": "hi",
        "source": "kathbath",
        "utt_id": f"u{spk}-{official}-{i}",
        "sentence_id": f"s-{text}",
        "speaker_id": f"spk{spk}",
        "gender": "female",
        "audio_relpath": "x",
        "official_split": official,
        "text": text,
    }


def test_kathbath_test_speakers_are_removed_from_train():
    rows = [_kb_row(s, "train", f"t{s}-{i}", i) for s in range(30) for i in range(3)]
    rows += [_kb_row(s, "valid", f"v{s}", 0) for s in range(25, 35)]  # speakers 25-29 also in train
    kept, stats = kathbath.assign_splits(rows, seed=0)
    assert_disjoint(kept, ["speaker_id", "sentence_id", "utt_id"])
    test_spk = {r["speaker_id"] for r in kept if r["split"] == "test"}
    assert test_spk == {f"spk{s}" for s in range(25, 35)}
    assert stats["dropped"]["hi_train_row_from_test_speaker"] == 5 * 3
    assert any(r["split"] == "devel" for r in kept)


def test_kathbath_shared_sentence_kept_in_train_only():
    rows = [_kb_row(1, "train", "same", 0), _kb_row(2, "valid", "same", 0), _kb_row(3, "valid", "other", 0)]
    kept, _ = kathbath.assign_splits(rows, seed=0)
    assert {r["split"] for r in kept if r["text"] == "same"} <= {"train", "devel"}


# ------------------------------------------------------------ grid


def _utts(n, split="test", source="kathbath"):
    return [
        {
            "utt_id": f"{source}-{i}",
            "speaker_id": f"spk{i % 3}",
            "source": source,
            "lang": "hi",
            "task": "asr",
            "split": split,
            "audio_relpath": f"a{i}",
        }
        for i in range(n)
    ]


def test_select_utterances_caps_per_speaker_and_is_deterministic():
    utts = _utts(30)
    a = select_utterances(utts, 0, {"kathbath": 4})
    assert len(a) == 12 and a == select_utterances(list(reversed(utts)), 0, {"kathbath": 4})
    assert len(select_utterances(utts, 0, {"kathbath": None})) == 30


def test_grid_pairs_tiers_and_reproduces_mix():
    utts = _utts(4)
    speech = {u["audio_relpath"]: (0.3 * np.sin(np.arange(SR * 2) / 7)).astype(np.float32) for u in utts}
    noise_rows = [
        {
            "noise_id": f"n{i}",
            "split": "test",
            "status": "ok",
            "category": "rain",
            "category_group": "natural_soundscapes",
            "audio_relpath": f"n{i}",
        }
        for i in range(3)
    ]
    noise_rows.append(
        {
            "noise_id": "train-only",
            "split": "train",
            "status": "ok",
            "category": "dog",
            "category_group": "animals",
            "audio_relpath": "nt",
        }
    )
    noise_audio = {n["audio_relpath"]: noise_clip(3.0) for n in noise_rows}
    grid = build_grid(utts, speech, noise_rows, noise_audio, seed=0)
    assert len(grid) == len(utts) * len(SNR_GRID)
    assert all(g["noise_id"] != "train-only" for g in grid)  # test utterances only get test noise
    for u in utts:
        rows = [g for g in grid if g["utt_id"] == u["utt_id"]]
        noisy = [g for g in rows if g["target_snr_db"] is not None]
        assert len({(g["noise_id"], g["noise_offset"]) for g in noisy}) == 1  # same noise at every tier
        assert all(abs(g["achieved_snr_db"] - g["target_snr_db"]) < 1e-3 for g in noisy)
        g = noisy[-1]
        n = next(r for r in noise_rows if r["noise_id"] == g["noise_id"])
        clip = noise_audio[n["audio_relpath"]]
        _, info = mix_at_snr(
            speech[u["audio_relpath"]], clip, g["target_snr_db"], g["seed"], g["noise_offset"]
        )
        assert abs(info.achieved_snr_db - g["achieved_snr_db"]) < 1e-3  # replay from manifest fields


def test_grid_records_rejected_silent_speech():
    utts = _utts(1)
    speech = {"a0": np.zeros(SR, dtype=np.float32)}
    noise_rows = [
        {
            "noise_id": "n0",
            "split": "test",
            "status": "ok",
            "category": "rain",
            "category_group": "natural_soundscapes",
            "audio_relpath": "n0",
        }
    ]
    grid = build_grid(utts, speech, noise_rows, {"n0": noise_clip(2.0)}, seed=0)
    assert all(g["status"] == "rejected" for g in grid)


def test_grid_fails_clearly_without_noise_for_the_split():
    utts = _utts(1)  # test split, but only train noise is available
    noise_rows = [
        {
            "noise_id": "n0",
            "split": "train",
            "status": "ok",
            "category": "dog",
            "category_group": "animals",
            "audio_relpath": "n0",
        }
    ]
    with pytest.raises(ValueError, match="no usable noise clips in split 'test'"):
        build_grid(utts, {"a0": noise_clip(1.0)}, noise_rows, {"n0": noise_clip(2.0)}, seed=0)
