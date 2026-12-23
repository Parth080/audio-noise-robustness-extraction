"""Kathbath (Hindi, Marathi read speech) -> manifest rows.

Reads the parquet shards that `scripts/download_data.py kathbath` places under
`<raw>/kathbath/<language>/`; any subset of shards works. Audio stays inside the
shards and is referenced as `<language>/<shard>.parquet#<fname>`.

Kathbath's validation speakers partly overlap its training speakers, while its
sentences do not overlap. Splits:
- test  = all official-valid rows (about 20 speakers per language, both genders)
- train/devel = official-train rows from speakers NOT in the test set; a seeded 10%
  of those speakers go to devel
Official-train rows from test speakers are dropped, so test speakers are unseen.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow.parquet as pq

from anr.data.splits import assign_groups
from anr.metrics import normalize_text

SPLIT_VERSION = "kathbath-split-v2"
LANGS = {"hindi": "hi", "marathi": "mr"}
DEVEL_SPEAKER_FRACTION = 0.1


def iter_parquet(raw_dir: Path, lang: str, with_audio: bool = False) -> Iterator[tuple[str, dict]]:
    """Yield (relpath, row) for each row of the downloaded shards of one language."""
    cols = ["fname", "text", "duration", "gender", "speaker_id"] + (["audio_filepath"] if with_audio else [])
    for path in sorted((raw_dir / lang).glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=cols):
            for row in batch.to_pylist():
                yield f"{lang}/{path.name}", row


def load_rows(raw_dir: Path, with_audio_stats: bool = True) -> list[dict]:
    """One row per recording, with its official split (from the shard name) and speaker.

    With `with_audio_stats`, the audio bytes are read to record `source_digest`.
    """
    rows = []
    for lang, code in LANGS.items():
        for relpath, r in iter_parquet(raw_dir, lang, with_audio=with_audio_stats):
            official = "valid" if "/valid-" in relpath else "train"
            row = {
                "task": "asr",
                "lang": code,
                "source": "kathbath",
                "utt_id": f"kathbath-{code}-{Path(r['fname']).stem}",
                "sentence_id": f"kathbath-{code}-{normalize_text(r['text'])}",
                "speaker_id": f"kathbath-{code}-{r['speaker_id']}",
                "gender": r["gender"].lower(),
                "audio_relpath": f"{relpath}#{r['fname']}",
                "official_split": official,
                "text": r["text"],
                "label_source": "kathbath transcript (official release)",
                "duration_s": round(r["duration"], 4),
            }
            if with_audio_stats:
                row["source_digest"] = hashlib.sha256(r["audio_filepath"]["bytes"]).hexdigest()[:16]
            rows.append(row)
    return rows


def _counts(keys: Iterable[tuple[str, ...]]) -> dict[str, int]:
    """Count key tuples; returns {"a/b": n} sorted by key."""
    return {"/".join(k): n for k, n in sorted(Counter(keys).items())}


def assign_splits(rows: list[dict], seed: int) -> tuple[list[dict], dict]:
    """Assign test/devel/train as described in the module docstring.

    Returns (kept rows with `split` and `split_version`, stats with drop reasons and
    per-language row, speaker and gender counts).
    """
    test_speakers = {r["speaker_id"] for r in rows if r["official_split"] == "valid"}
    train_speakers = {r["speaker_id"] for r in rows if r["official_split"] == "train"} - test_speakers
    speaker_split = assign_groups(
        sorted(train_speakers),
        seed,
        {"devel": DEVEL_SPEAKER_FRACTION, "train": 1 - DEVEL_SPEAKER_FRACTION},
        salt="kathbath-speaker",
    )
    kept, dropped = [], Counter()
    for r in rows:
        if r["official_split"] == "valid":
            split = "test"
        elif r["speaker_id"] in test_speakers:
            dropped[f"{r['lang']}_train_row_from_test_speaker"] += 1
            continue
        else:
            split = speaker_split[r["speaker_id"]]
        kept.append({**r, "split": split, "split_version": SPLIT_VERSION})

    # Kathbath reuses prompts across speakers, so the same sentence can land in two splits.
    # Rows of such sentences are kept only if they are in train; devel/test copies are dropped.
    splits_by_sentence: dict[str, set[str]] = defaultdict(set)
    for r in kept:
        splits_by_sentence[r["sentence_id"]].add(r["split"])
    final = []
    for r in kept:
        if len(splits_by_sentence[r["sentence_id"]]) > 1 and r["split"] != "train":
            dropped[f"{r['lang']}_{r['split']}_text_also_in_other_split"] += 1
            continue
        final.append(r)

    speakers = {(r["speaker_id"], r["lang"], r["split"]) for r in final}
    stats = {
        "n_input": len(rows),
        "n_kept": len(final),
        "dropped": dict(dropped),
        "rows_per_split": _counts((r["lang"], r["split"]) for r in final),
        "speakers_per_split": _counts((lang, split) for _, lang, split in speakers),
        "gender_per_split": _counts((r["lang"], r["split"], r["gender"]) for r in final),
    }
    return final, stats
