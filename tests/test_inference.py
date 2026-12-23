"""Chunked file transcription: window layout, overlap merging and partial results (no model)."""

import numpy as np
import pytest
import soundfile as sf

from anr.inference import chunk_windows, merge_overlap, transcribe_file


def test_windows_stop_at_end_and_cover_partial_tail():
    assert list(chunk_windows(4, 5, 2)) == [(0, 4)]
    assert list(chunk_windows(5, 5, 2)) == [(0, 5)]
    assert list(chunk_windows(12, 5, 2)) == [(0, 5), (3, 8), (6, 11), (9, 12)]


def test_merge_preserves_surface_text_and_adjacent_words_without_overlap():
    assert merge_overlap("Please set an", "SET an alarm", 1.0) == "Please set an alarm"
    assert merge_overlap("एक शब्द", "शब्द आणि पुढे", 0.0) == "एक शब्द शब्द आणि पुढे"


def test_merge_keeps_a_single_repeated_word_but_drops_a_lone_overlap_word():
    # One shared word is not taken as overlap ("the the" can be real speech)...
    assert merge_overlap("turn on the", "the lights", 2.0) == "turn on the the lights"
    # ...unless one side is just that word.
    assert merge_overlap("turn on the", "the", 2.0) == "turn on the"


def test_invalid_settings_are_rejected_before_reading_audio(tmp_path):
    with pytest.raises(ValueError, match="chunk_seconds"):
        transcribe_file(tmp_path / "unused.wav", str, chunk_seconds=31, overlap_seconds=0, timeout_seconds=1)


def test_chunked_file_resamples_merges_and_reports_partial_failure(tmp_path):
    path = tmp_path / "audio.wav"
    sf.write(path, np.full((8_000 * 4, 2), 0.2), 8_000)
    texts = iter(["please set an", "set an alarm", "at seven"])

    def transcribe(samples):
        assert samples.shape == (32_000,)
        return next(texts)

    complete = transcribe_file(path, transcribe, 2, 1, 30)
    assert complete["status"] == "complete"
    assert complete["transcript"] == "please set an alarm at seven"
    assert [(c["start_s"], c["end_s"]) for c in complete["chunks"]] == [(0, 2), (1, 3), (2, 4)]

    texts = iter(["please set an", None, "set an alarm"])

    def intermittent(samples):
        text = next(texts)
        if text is None:
            raise RuntimeError("model error")
        return text

    partial = transcribe_file(path, intermittent, 2, 1, 30)
    assert partial["status"] == "partial"
    assert partial["transcript"] == "please set an set an alarm"
    assert [c["status"] for c in partial["chunks"]] == ["ok", "error", "ok"]
