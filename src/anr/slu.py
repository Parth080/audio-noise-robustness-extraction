"""Spoken-language understanding (Job 2): transcript -> intent, slots, abstain.

The extractor is a small instruction-tuned text model fine-tuned on SLURP's gold
transcripts and then frozen, so differences in extraction quality between ASR
checkpoints come only from their transcripts.

Abstention: a transcript with no usable command must produce
    {"intent": null, "slots": [], "abstain": true}
The labelled "insufficient evidence" examples are Whisper transcripts of noise-only
ESC-50 clips (no speech is present, so abstaining is correct by construction), plus the
empty transcript.
"""

from __future__ import annotations

import json

from anr.metrics import SCHEMA_VERSION, normalize_text

PROMPT_VERSION = "slu-prompt-v2"
# v2: transcripts are normalized (lowercase, punctuation removed) before prompting. In v1 the
# training commands were lowercase SLURP text while the abstain examples were Whisper output
# ("Thank you."), so the extractor learned to refuse anything capitalised or punctuated:
# on the same 400 clean commands, false refusals were 40.0% as written vs 0.8% lowercased.
# Transcripts are cut to this many characters (at a word boundary). SLURP's longest gold
# transcript is 181 characters and 99.9% of English ASR outputs are under 105; only runaway
# repetition loops on noise are longer, and those carry no usable command.
MAX_TRANSCRIPT_CHARS = 300


def clip_transcript(text: str, limit: int = MAX_TRANSCRIPT_CHARS) -> str:
    """Normalize (lowercase, no punctuation) and cut to `limit` characters at a word boundary."""
    text = normalize_text(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return cut[: cut.rfind(" ")] if " " in cut else cut


INSTRUCTION = (
    "You extract the user's request from a voice-assistant transcript. "
    "Reply with one JSON object and nothing else: "
    '{"intent": "<intent>", "slots": [{"type": "<slot type>", "value": "<words from the transcript>"}], '
    '"abstain": false}. '
    "Slot values must be words that appear in the transcript. "
    "If the transcript contains no usable command (empty, background noise, or unintelligible), reply "
    '{"intent": null, "slots": [], "abstain": true}.'
)


def messages(transcript: str) -> list[dict]:
    return [{"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": f"Transcript: {clip_transcript(transcript)}"}]


def target(intent: str | None, slots: list[dict]) -> str:
    """Canonical JSON answer (schema SCHEMA_VERSION)."""
    if intent is None:
        return json.dumps({"intent": None, "slots": [], "abstain": True})
    return json.dumps({"intent": intent, "slots": [{"type": s["type"], "value": s["value"]} for s in slots],
                       "abstain": False}, ensure_ascii=False)


def example(transcript: str, intent: str | None, slots: list[dict], source_id: str) -> dict:
    return {"id": source_id, "messages": messages(transcript), "target": target(intent, slots),
            "prompt_version": PROMPT_VERSION, "schema_version": SCHEMA_VERSION}
