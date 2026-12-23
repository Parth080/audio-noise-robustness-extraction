"""Training examples for Whisper LoRA: clean/noisy mixing, labels, and batching.

- Each example is a train-split utterance. With probability `p_clean` it stays clean;
  otherwise it is mixed with a train-split noise clip at an SNR drawn from `snr_choices`.
  The draw is seeded by (seed, epoch, utt_id), so a given epoch is reproducible and
  independent of batch order or resume point.
- Labels follow Whisper's decoder format:
    <|startoftranscript|><|lang|><|transcribe|><|notimestamps|> text <|endoftext|>
  The model sees the full sequence as decoder input (shifted right); only the text
  tokens and <|endoftext|> are supervised. The targets that are still prompt tokens
  (lang, task, notimestamps) are masked with -100.
- Batches group transcripts of similar length; the batch order is shuffled per epoch.

Used by scripts/train_asr.py (SFT) and, for labels and collation, scripts/train_dpo.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from anr.asr import LANG_NAMES
from anr.mixing import derive_seed, mix_at_snr, pick_offset

IGNORE = -100  # label value skipped by the cross-entropy loss
N_PROMPT = 4  # sot, language, task, notimestamps


@dataclass(frozen=True)
class MixPolicy:
    """How training examples are corrupted: clean probability, SNR choices and base seed."""

    p_clean: float = 0.3
    snr_choices: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0)
    seed: int = 0

    def draw(self, epoch: int, utt_id: str, noise_ids: list[str]) -> tuple[float | None, str | None, int]:
        """(snr or None for clean, noise id, mix seed) for one example in one epoch.

        Clean examples return (None, None, 0).
        """
        rng = np.random.default_rng(derive_seed(self.seed, "train-mix", str(epoch), utt_id))
        if rng.random() < self.p_clean:
            return None, None, 0
        snr = float(rng.choice(self.snr_choices))
        nid = noise_ids[int(rng.integers(len(noise_ids)))]
        return snr, nid, derive_seed(self.seed, "train-mix-offset", str(epoch), utt_id, nid)


def make_example(audio: np.ndarray, noise: np.ndarray | None, snr: float | None, mix_seed: int) -> np.ndarray:
    """Training audio for one draw of `MixPolicy.draw`: the clean clip, or a seeded noisy mix."""
    if snr is None:
        return audio
    if noise is None:
        raise ValueError("a noise clip is required when snr is set")
    offset = pick_offset(len(noise), len(audio), mix_seed)
    mixed, _ = mix_at_snr(audio, noise, snr, mix_seed, offset)
    return mixed


def encode_labels(tokenizer, text: str, lang: str) -> list[int]:
    """Full decoder token sequence (prompt + text + eot) for one transcript."""
    tokenizer.set_prefix_tokens(language=LANG_NAMES[lang], task="transcribe", predict_timestamps=False)
    ids = tokenizer(text).input_ids
    if ids[-1] != tokenizer.eos_token_id:
        raise ValueError("tokenizer did not append <|endoftext|>")
    return ids


def collate(
    features: list[np.ndarray], label_ids: list[list[int]], pad_id: int, max_label_len: int = 448
) -> dict:
    """Stack log-mel features; build decoder inputs and masked labels.

    decoder_input_ids = ids[:-1], labels = ids[1:], with the prompt positions masked so
    the loss covers only the transcript tokens and <|endoftext|>.
    """
    if any(len(ids) > max_label_len for ids in label_ids):
        raise ValueError("label sequence longer than the decoder can hold")
    width = max(len(ids) for ids in label_ids) - 1
    dec = torch.full((len(label_ids), width), pad_id, dtype=torch.long)
    lab = torch.full((len(label_ids), width), IGNORE, dtype=torch.long)
    for i, ids in enumerate(label_ids):
        seq = torch.tensor(ids, dtype=torch.long)
        dec[i, : len(ids) - 1] = seq[:-1]
        lab[i, : len(ids) - 1] = seq[1:]
        lab[i, : N_PROMPT - 1] = IGNORE  # targets for lang/task/notimestamps are given, not learned
    return {"input_features": torch.from_numpy(np.stack(features)), "decoder_input_ids": dec, "labels": lab}


def length_buckets(items: list[dict], batch_size: int, rng: np.random.Generator) -> list[list[dict]]:
    """Batches of similar transcript length (less label padding), in shuffled batch order."""
    items = sorted(items, key=lambda r: (len(r["text"]), r["utt_id"]))
    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def select_train(utts: list[dict], caps: dict, seed: int) -> list[dict]:
    """Seeded subset of train-split utterances: `caps[source]` per source, split evenly over languages.

    Each language gets `cap // n_languages` utterances (the remainder is dropped), chosen by a
    per-utterance hash so the subset does not depend on input order. Sorted by utt_id.
    """
    out = []
    for source, cap in caps.items():
        pool = [u for u in utts if u["split"] == "train" and u["source"] == source]
        langs = sorted({u["lang"] for u in pool})
        for lang in langs:
            rows = sorted(
                (u for u in pool if u["lang"] == lang),
                key=lambda u: derive_seed(seed, "train-select", u["utt_id"]),
            )
            out += rows[: cap // len(langs)]
    return sorted(out, key=lambda u: u["utt_id"])
