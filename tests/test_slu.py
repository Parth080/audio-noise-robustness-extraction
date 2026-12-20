import json

from anr.metrics import parse_extraction
from anr.slu import MAX_TRANSCRIPT_CHARS, clip_transcript, example, messages, target


def test_target_round_trips_through_the_parser():
    t = target("alarm_set", [{"type": "time", "value": "seven am"}])
    parsed, err = parse_extraction(t, "en")
    assert err is None and parsed.intent == "alarm_set" and parsed.slots == (("time", "7 am"),)
    parsed, err = parse_extraction(target(None, []))
    assert err is None and parsed.abstain


def test_clip_transcript_keeps_short_text_and_cuts_long_at_word_boundary():
    assert clip_transcript("  wake me up  ") == "wake me up"
    long = "thank you " * 100
    cut = clip_transcript(long)
    assert len(cut) <= MAX_TRANSCRIPT_CHARS and not cut.endswith(" ") and long.startswith(cut)


def test_example_shape():
    ex = example("wake me up at seven", "alarm_set", [{"type": "time", "value": "seven"}], "s1")
    assert ex["messages"] == messages("wake me up at seven")
    assert json.loads(ex["target"])["abstain"] is False
