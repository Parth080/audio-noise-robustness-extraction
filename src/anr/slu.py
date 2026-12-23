"""Spoken-language understanding: transcript -> intent, slots, abstain.

The extractor is a small instruction-tuned text model fine-tuned on SLURP's gold
transcripts and then frozen, so differences in extraction quality between ASR
checkpoints come only from their transcripts.

Abstention: a transcript with no usable command must produce
    {"intent": null, "slots": [], "abstain": true}
The labelled "insufficient evidence" examples are Whisper transcripts of noise-only
ESC-50 clips (no speech is present, so abstaining is correct by construction), plus the
empty transcript.

Usage:
    example(text, intent, slots, utt_id)   # one training record (messages + JSON target)
    IntentExtractor(model_id, revision, adapter_dir, device, dtype).generate(transcripts)
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING

from anr.metrics import SCHEMA_VERSION, normalize_text

if TYPE_CHECKING:
    import torch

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
    """Normalize (lowercase, no punctuation) and cut to `limit` characters at a word boundary.

    The language-neutral normalizer is used even for English, so numbers and spellings stay
    as written. When the cut lands exactly at the end of a word, that word is dropped too
    (unless it is the only one); a single word longer than `limit` is cut mid-word.
    """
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
    """Chat messages for one transcript (system instruction + clipped transcript)."""
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": f"Transcript: {clip_transcript(transcript)}"},
    ]


class IntentExtractor:
    """Base model with the extractor LoRA merged in, for greedy batched generation."""

    def __init__(self, model_id: str, revision: str, adapter: str, device: str, dtype: torch.dtype):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
        self.model = PeftModel.from_pretrained(base, adapter).merge_and_unload().to(device).eval()
        self.device = device

    def generate(
        self, transcripts: list[str], batch_size: int = 32, progress: Callable[[int, int], None] | None = None
    ) -> list[str]:
        """Raw model output for each transcript, in input order.

        Decoding is greedy with at most 128 new tokens. Other settings come from the pinned
        model revision's generation_config.json; for Qwen2.5-1.5B-Instruct that includes
        repetition_penalty=1.1, which also applies to tokens in the prompt.
        `progress(done, total)` is called after each batch of unique prompts.
        """
        import torch

        # Run each distinct prompt once, with similar lengths in the same batch.
        normalized = [clip_transcript(t) for t in transcripts]
        unique = sorted(set(normalized), key=lambda s: (len(s), s))
        answers = {}
        tok = self.tokenizer
        with torch.inference_mode():
            for i in range(0, len(unique), batch_size):
                batch = unique[i : i + batch_size]
                prompts = [
                    tok.apply_chat_template(messages(t), add_generation_prompt=True, tokenize=False)
                    for t in batch
                ]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                    self.device
                )
                # Inputs are left-padded, so every completion starts at the same column.
                ids = self.model.generate(
                    **enc, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id
                )
                completions = ids[:, enc["input_ids"].shape[1] :]
                answers.update(
                    zip(batch, tok.batch_decode(completions, skip_special_tokens=True), strict=True)
                )
                if progress is not None:
                    progress(min(i + batch_size, len(unique)), len(unique))
        return [answers[t] for t in normalized]


def target(intent: str | None, slots: list[dict]) -> str:
    """Canonical JSON answer (schema SCHEMA_VERSION)."""
    if intent is None:
        return json.dumps({"intent": None, "slots": [], "abstain": True})
    return json.dumps(
        {
            "intent": intent,
            "slots": [{"type": s["type"], "value": s["value"]} for s in slots],
            "abstain": False,
        },
        ensure_ascii=False,
    )


def example(transcript: str, intent: str | None, slots: list[dict], source_id: str) -> dict:
    """One supervised training record: chat messages, JSON target and version tags."""
    return {
        "id": source_id,
        "messages": messages(transcript),
        "target": target(intent, slots),
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
