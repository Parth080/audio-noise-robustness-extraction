"""Split assignment, leakage checks and SLURP loading on tiny synthetic corpora."""

import json

import pytest

from anr.data.slurp import assign_splits, load_rows, parse_annotation
from anr.data.splits import assert_disjoint, assign_groups, find_leaks

# ------------------------------------------------------------ split assignment


def test_assign_groups_is_order_independent_and_complete():
    groups = [f"spk{i}" for i in range(100)]
    a = assign_groups(groups, seed=0, fractions={"train": 0.6, "devel": 0.15, "test": 0.25})
    b = assign_groups(
        list(reversed(groups)) + groups, seed=0, fractions={"train": 0.6, "devel": 0.15, "test": 0.25}
    )
    assert a == b and set(a) == set(groups)
    counts = {s: sum(v == s for v in a.values()) for s in ("train", "devel", "test")}
    assert counts == {"train": 60, "devel": 15, "test": 25}


def test_assign_groups_changes_with_seed():
    groups = [f"spk{i}" for i in range(50)]
    fr = {"train": 0.5, "test": 0.5}
    assert assign_groups(groups, 0, fr) != assign_groups(groups, 1, fr)


def test_assign_groups_rejects_bad_fractions():
    with pytest.raises(ValueError):
        assign_groups(["a"], 0, {"train": 0.5, "test": 0.4})


def test_find_leaks_and_assert_disjoint():
    rows = [{"spk": "a", "split": "train"}, {"spk": "a", "split": "test"}, {"spk": "b", "split": "test"}]
    assert find_leaks(rows, "spk") == {"a": {"train", "test"}}
    with pytest.raises(AssertionError):
        assert_disjoint(rows, ["spk"])
    assert_disjoint(rows[1:], ["spk"])


# ------------------------------------------------------------ SLURP


def test_parse_annotation():
    assert parse_annotation("wake me up at [time : seven am] [date : tomorrow]") == [
        {"type": "time", "value": "seven am"},
        {"type": "date", "value": "tomorrow"},
    ]
    assert parse_annotation("no slots here") == []
    with pytest.raises(ValueError):
        parse_annotation("broken [time seven am]")


def _write_slurp_fixture(d, n_speakers=20):
    """Tiny SLURP-shaped corpus: each sentence is recorded by every speaker."""
    meta = {}
    sid = 0
    for official in ("train", "devel", "test"):
        lines = []
        for k in range(3):
            recs, mrecs = [], {}
            for s in range(n_speakers):
                f = f"audio-{sid}-{s}-headset.flac"
                recs += [
                    {"file": f, "status": "correct"},
                    {"file": f.replace("-headset", ""), "status": "correct"},
                ]
                mrecs[f] = mrecs[f.replace("-headset", "")] = {"recid": sid * 100 + s, "usrid": f"U{s}"}
            text = "same text everywhere" if k == 0 else f"{official} sentence {k}"
            lines.append(
                json.dumps(
                    {
                        "slurp_id": sid,
                        "sentence": text,
                        "sentence_annotation": text,
                        "intent": "set" if k == 1 else "alarm_set",
                        "scenario": "alarm",
                        "action": "set",
                        "recordings": recs,
                    }
                )
            )
            meta[str(sid)] = {"recordings": mrecs}
            sid += 1
        (d / f"{official}.jsonl").write_text("\n".join(lines) + "\n")
    (d / "metadata.json").write_text(json.dumps(meta))


def test_slurp_split_is_speaker_sentence_and_text_disjoint(tmp_path):
    _write_slurp_fixture(tmp_path)
    rows = load_rows(tmp_path)
    assert all(r["audio_relpath"].endswith("-headset.flac") for r in rows)  # far-field excluded
    kept, stats = assign_splits(rows, seed=0)
    assert_disjoint(kept, ["speaker_id", "sentence_id", "utt_id"])
    assert all(r["split"] == r["official_split"] for r in kept)
    # "same text everywhere" exists in every official split; it must survive only in train.
    assert {r["split"] for r in kept if r["text"] == "same text everywhere"} == {"train"}
    assert stats["n_kept"] + sum(stats["dropped"].values()) == stats["n_input"]


def test_slurp_split_is_deterministic(tmp_path):
    _write_slurp_fixture(tmp_path)
    rows = load_rows(tmp_path)
    assert assign_splits(rows, 0)[0] == assign_splits(rows, 0)[0]


def test_slurp_intent_is_scenario_action_even_when_raw_field_is_malformed(tmp_path):
    _write_slurp_fixture(tmp_path)
    rows = load_rows(tmp_path)
    assert {r["intent"] for r in rows} == {"alarm_set"}
    assert "set" in {r["intent_raw"] for r in rows}  # the malformed raw value is kept for traceability
