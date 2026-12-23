"""Transcript and extraction metrics.

Transcription (version NORM_VERSION):
- Hindi/Marathi (and any non-English text): Unicode NFC, lowercase, punctuation and
  symbols replaced by spaces, whitespace collapsed. Combining marks (Indic vowel
  signs, viramas) are kept.
- English: Whisper's standard English normalizer first (numbers to digits, British to
  American spelling, contractions, fillers removed), then the steps above.
- WER/CER are corpus-level: total edits / total reference words (or characters).
  Substitution, deletion and insertion counts are returned so errors can be analyzed.

Extraction (schema version SCHEMA_VERSION), one JSON object per utterance:
    {"intent": "alarm_set", "slots": [{"type": "time", "value": "seven am"}], "abstain": false}
- An abstaining output ("abstain": true) has intent null and no slots.
- Slots are compared as a multiset of (type, normalized value), so a slot that
  appears twice must be predicted twice to get full credit.
- Intent accuracy uses all intelligible references as its denominator, so an
  abstention on clear audio counts as wrong.

Usage:
    word_edits(refs, hyps, lang="hi").rate                      # corpus WER
    scores, records = score_extractions(gold, raw_outputs, lang="en")
    scores.summary()                                            # rates, F1, counts
"""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import jiwer

NORM_VERSION = "norm-v2"  # v2: Whisper English normalizer for lang="en"
SCHEMA_VERSION = "schema-v1"
METRICS_VERSION = "metrics-v2"  # v2: slot values normalized with the language normalizer


@functools.cache
def _english_normalizer():
    """Whisper's English normalizer, built once. Imported lazily because it pulls in transformers.

    The spelling map is vendored (see resources/README.md) so normalization does not
    depend on downloading the Whisper tokenizer files.
    """
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    spelling = Path(__file__).parent / "resources" / "whisper_english_spelling.json"
    return EnglishTextNormalizer(json.loads(spelling.read_text(encoding="utf-8")))


def normalize_text(text: str, lang: str | None = None) -> str:
    """Normalize text for scoring (NORM_VERSION); `lang="en"` adds Whisper's English rules."""
    if lang == "en":
        text = _english_normalizer()(text)
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class EditCounts:
    """Corpus-level edit counts; `rate` is WER or CER depending on the unit counted."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float | None:
        return self.errors / self.ref_len if self.ref_len else None

    def to_dict(self) -> dict:
        return {**asdict(self), "errors": self.errors, "rate": self.rate}


def _counts(out: jiwer.WordOutput | jiwer.CharacterOutput, ref_len: int) -> EditCounts:
    return EditCounts(out.substitutions, out.deletions, out.insertions, out.hits, ref_len)


def word_edits(refs: list[str], hyps: list[str], lang: str | None = None) -> EditCounts:
    """Corpus word edits over normalized text. Empty references are not allowed."""
    refs_n, hyps_n = [normalize_text(r, lang) for r in refs], [normalize_text(h, lang) for h in hyps]
    if any(not r for r in refs_n):
        raise ValueError("empty reference after normalization")
    return _counts(jiwer.process_words(refs_n, hyps_n), sum(len(r.split()) for r in refs_n))


def char_edits(refs: list[str], hyps: list[str], lang: str | None = None) -> EditCounts:
    """Corpus character edits over normalized text (spaces count as characters)."""
    refs_n, hyps_n = [normalize_text(r, lang) for r in refs], [normalize_text(h, lang) for h in hyps]
    if any(not r for r in refs_n):
        raise ValueError("empty reference after normalization")
    return _counts(jiwer.process_characters(refs_n, hyps_n), sum(len(r) for r in refs_n))


# ---------------------------------------------------------------- extraction


@dataclass(frozen=True)
class Extraction:
    """Normalized intent, slots as (type, value) pairs, and the abstain flag."""

    intent: str | None
    slots: tuple[tuple[str, str], ...]
    abstain: bool


def parse_extraction(raw: str, lang: str | None = None) -> tuple[Extraction | None, str | None]:
    """Parse model output into an Extraction. Returns (parsed, error); one of them is None.

    Slot values are normalized with `normalize_text(value, lang)`, so for English "seven am"
    and "7 am" compare equal, as they do for transcripts.

    The text from the first "{" to the last "}" is parsed, so wrappers such as code fences
    are tolerated, but two separate objects in one output fail as "invalid_json".
    A missing "abstain" key means False, and a missing "slots" key means no slots.
    """
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None, "no_json_object"
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_an_object"
    abstain = obj.get("abstain", False)
    if not isinstance(abstain, bool):
        return None, "abstain_not_bool"
    intent = obj.get("intent")
    slots_raw = obj.get("slots", [])
    if not isinstance(slots_raw, list):
        return None, "slots_not_list"
    slots = []
    for s in slots_raw:
        if not (isinstance(s, dict) and isinstance(s.get("type"), str) and isinstance(s.get("value"), str)):
            return None, "bad_slot"
        slots.append((s["type"].strip().lower(), normalize_text(s["value"], lang)))
    if abstain:
        if intent not in (None, "") or slots:
            return None, "abstain_with_content"
        return Extraction(None, (), True), None
    if not isinstance(intent, str) or not intent.strip():
        return None, "missing_intent"
    return Extraction(intent.strip().lower(), tuple(slots), False), None


@dataclass
class ExtractionScores:
    """Running counts from `score_extractions`; `summary()` adds the derived rates.

    `unknown_intent` counts predictions on intelligible references whose intent is not in
    `known_intents`. Field order is the key order of the written summaries.
    """

    n: int
    n_intelligible: int
    n_unintelligible: int
    schema_pass: int
    intent_correct: int
    unknown_intent: int
    slot_tp: int
    slot_fp: int
    slot_fn: int
    abstain_on_unintelligible: int
    false_refusals: int
    metrics_version: str = METRICS_VERSION

    def summary(self) -> dict:
        """All counts plus derived rates; a rate is None when its denominator is zero."""

        def div(a: int, b: int) -> float | None:
            return a / b if b else None

        p = div(self.slot_tp, self.slot_tp + self.slot_fp)
        r = div(self.slot_tp, self.slot_tp + self.slot_fn)
        total = 2 * self.slot_tp + self.slot_fp + self.slot_fn  # F1 = 2TP / (2TP + FP + FN)
        f1 = 2 * self.slot_tp / total if total else None
        return {
            **asdict(self),
            "schema_pass_rate": div(self.schema_pass, self.n),
            "intent_accuracy": div(self.intent_correct, self.n_intelligible),
            "slot_precision": p,
            "slot_recall": r,
            "slot_f1": f1,
            "abstention_rate_unintelligible": div(self.abstain_on_unintelligible, self.n_unintelligible),
            "false_refusal_rate": div(self.false_refusals, self.n_intelligible),
        }


def reference_extraction(intent: str | None, slots: list[dict], lang: str | None = None) -> Extraction:
    """Gold labels in the same normalized form that `parse_extraction` produces."""
    if intent is None:
        return Extraction(None, (), True)
    return Extraction(
        intent.strip().lower(),
        tuple((s["type"].strip().lower(), normalize_text(s["value"], lang)) for s in slots),
        False,
    )


def score_extractions(
    refs: list[Extraction],
    raw_outputs: list[str],
    known_intents: set[str] | None = None,
    lang: str | None = None,
) -> tuple[ExtractionScores, list[dict]]:
    """Score raw model outputs against references.

    A reference with abstain=True marks unintelligible audio, where abstaining is correct.
    An output that fails to parse counts as a schema failure, a wrong intent and missed
    slots; it is not counted as a refusal. Returns aggregate counts and one record per
    utterance.
    """
    if len(refs) != len(raw_outputs):
        raise ValueError("refs and outputs differ in length")
    s = ExtractionScores(len(refs), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    records = []
    for ref, raw in zip(refs, raw_outputs, strict=True):
        pred, err = parse_extraction(raw, lang)
        rec = {"schema_ok": pred is not None, "schema_error": err, "ref_abstain": ref.abstain}
        if pred is not None:
            s.schema_pass += 1
        if ref.abstain:
            s.n_unintelligible += 1
            ok = pred is not None and pred.abstain
            s.abstain_on_unintelligible += ok
            rec["abstained"] = ok
            records.append(rec)
            continue

        s.n_intelligible += 1
        ref_slots = Counter(ref.slots)
        if pred is None:
            s.slot_fn += sum(ref_slots.values())
            rec.update(intent_correct=False, tp=0, fp=0, fn=sum(ref_slots.values()))
            records.append(rec)
            continue
        if pred.abstain:
            s.false_refusals += 1
        intent_ok = (not pred.abstain) and pred.intent == ref.intent
        s.intent_correct += intent_ok
        if known_intents is not None and pred.intent is not None and pred.intent not in known_intents:
            s.unknown_intent += 1
        pred_slots = Counter(pred.slots)
        tp = sum((ref_slots & pred_slots).values())
        fp = sum(pred_slots.values()) - tp
        fn = sum(ref_slots.values()) - tp
        s.slot_tp, s.slot_fp, s.slot_fn = s.slot_tp + tp, s.slot_fp + fp, s.slot_fn + fn
        rec.update(intent_correct=intent_ok, pred_abstain=pred.abstain, tp=tp, fp=fp, fn=fn)
        records.append(rec)
    return s, records
