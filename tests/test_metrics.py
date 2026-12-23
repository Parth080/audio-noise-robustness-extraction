"""Text normalization, corpus WER/CER, extraction parsing and extraction scoring."""

import json

import pytest

from anr.metrics import (
    Extraction,
    char_edits,
    normalize_text,
    parse_extraction,
    reference_extraction,
    score_extractions,
    word_edits,
)


def out(intent=None, slots=(), abstain=False) -> str:
    return json.dumps(
        {"intent": intent, "slots": [{"type": t, "value": v} for t, v in slots], "abstain": abstain}
    )


def ref(intent, slots=()):
    return Extraction(intent, tuple(slots), False)


UNINTELLIGIBLE = Extraction(None, (), True)


# ------------------------------------------------------------ normalization


def test_normalize_keeps_devanagari_marks():
    assert normalize_text("नमस्ते, दुनिया!") == "नमस्ते दुनिया"


def test_normalize_english():
    assert normalize_text("  Wake me UP at 7:00, please. ") == "wake me up at 7 00 please"


def test_normalize_composes_unicode():
    # U+0958 (precomposed qa) and U+0915 U+093C (ka + nukta) must compare equal.
    assert normalize_text("\u0958") == normalize_text("\u0915\u093c")


# ------------------------------------------------------------ WER / CER


def test_word_edits_known_counts():
    # Each case has a single minimal alignment, so the S/D/I split is unambiguous.
    e = word_edits(["wake me up at seven"], ["take me up at seven am please"])
    assert (e.substitutions, e.deletions, e.insertions, e.ref_len) == (1, 0, 2, 5)
    assert e.rate == pytest.approx(3 / 5)
    e = word_edits(["wake me up at seven"], ["wake up at seven"])
    assert (e.substitutions, e.deletions, e.insertions) == (0, 1, 0)


def test_wer_is_corpus_level_not_mean_of_utterances():
    # utt1: 1 error / 1 word ; utt2: 0 errors / 9 words -> corpus 1/10, not mean(1.0, 0.0)=0.5
    e = word_edits(
        ["hello", "one two three four five six seven eight nine"],
        ["yellow", "one two three four five six seven eight nine"],
    )
    assert e.rate == pytest.approx(0.1)


def test_char_edits_and_perfect_match():
    assert char_edits(["abc"], ["abd"]).rate == pytest.approx(1 / 3)
    assert word_edits(["Hello, world."], ["hello world"]).errors == 0


def test_empty_reference_rejected():
    with pytest.raises(ValueError):
        word_edits(["..."], ["x"])


# ------------------------------------------------------------ parsing


def test_parse_valid_and_code_fence():
    p, err = parse_extraction("```json\n" + out("alarm_set", [("time", "Seven AM")]) + "\n```")
    assert err is None and p == Extraction("alarm_set", (("time", "seven am"),), False)


@pytest.mark.parametrize(
    "raw,error",
    [
        ("no braces here", "no_json_object"),
        ("{not json}", "invalid_json"),
        ('{"intent": "x", "slots": "time"}', "slots_not_list"),
        ('{"intent": "x", "slots": [{"type": "time"}]}', "bad_slot"),
        ('{"intent": "", "slots": []}', "missing_intent"),
        ('{"intent": "x", "abstain": "yes"}', "abstain_not_bool"),
        ('{"intent": "x", "slots": [], "abstain": true}', "abstain_with_content"),
        ('{"intent": "x"} {"intent": "y"}', "invalid_json"),  # first "{" to last "}" is parsed
    ],
)
def test_parse_errors(raw, error):
    assert parse_extraction(raw) == (None, error)


# ------------------------------------------------------------ scoring


def test_slot_f1_with_repeated_slots():
    # ref has "place" twice; prediction has it once plus one wrong slot.
    r = ref("transport_ticket", [("place", "pune"), ("place", "mumbai"), ("date", "today")])
    o = out("transport_ticket", [("place", "pune"), ("date", "tomorrow")])
    s, recs = score_extractions([r], [o])
    assert (s.slot_tp, s.slot_fp, s.slot_fn) == (1, 1, 2)
    summ = s.summary()
    assert summ["slot_precision"] == pytest.approx(0.5)
    assert summ["slot_recall"] == pytest.approx(1 / 3)
    assert summ["slot_f1"] == pytest.approx(0.4)
    assert recs[0]["intent_correct"]


def test_duplicate_predicted_slot_counts_once_as_hit():
    r = ref("alarm_set", [("time", "seven am")])
    s, _ = score_extractions([r], [out("alarm_set", [("time", "seven am"), ("time", "seven am")])])
    assert (s.slot_tp, s.slot_fp, s.slot_fn) == (1, 1, 0)


def test_abstention_and_false_refusal():
    refs = [ref("alarm_set"), ref("play_music"), UNINTELLIGIBLE, UNINTELLIGIBLE]
    outs = [out(abstain=True), out("play_music"), out(abstain=True), out("alarm_set")]
    s, _ = score_extractions(refs, outs)
    summ = s.summary()
    assert summ["false_refusal_rate"] == pytest.approx(0.5)
    assert summ["intent_accuracy"] == pytest.approx(0.5)  # refusal counts as wrong
    assert summ["abstention_rate_unintelligible"] == pytest.approx(0.5)


def test_schema_failure_counts_missed_slots():
    s, recs = score_extractions([ref("alarm_set", [("time", "7")])], ["garbage"])
    assert s.schema_pass == 0 and s.slot_fn == 1 and s.intent_correct == 0
    assert recs[0]["schema_error"] == "no_json_object"


def test_unknown_intent_is_flagged():
    s, _ = score_extractions([ref("alarm_set")], [out("make_coffee")], known_intents={"alarm_set"})
    assert s.unknown_intent == 1 and s.intent_correct == 0


def test_no_slots_anywhere_gives_undefined_f1():
    s, _ = score_extractions([ref("alarm_query")], [out("alarm_query")])
    assert s.summary()["slot_f1"] is None


def test_english_normalizer_handles_numbers_and_spelling():
    assert normalize_text("wake me up at five am", "en") == normalize_text("Wake me up at 5am", "en")
    assert normalize_text("set the colour", "en") == normalize_text("Set the color.", "en")
    assert word_edits(["wake me up at five am"], ["Wake me up at 5am."], lang="en").errors == 0


def test_english_normalizer_not_applied_to_other_languages():
    assert normalize_text("नमस्ते, दुनिया!", "hi") == "नमस्ते दुनिया"
    assert normalize_text("five", "hi") == "five"


def test_english_slot_values_match_across_number_formats():
    gold = reference_extraction("alarm_set", [{"type": "time", "value": "seven am"}], lang="en")
    s, _ = score_extractions([gold], [out("alarm_set", [("time", "7 AM")])], lang="en")
    assert (s.slot_tp, s.slot_fp, s.slot_fn) == (1, 0, 0)


def test_reference_extraction_for_unintelligible():
    assert reference_extraction(None, []) == Extraction(None, (), True)
