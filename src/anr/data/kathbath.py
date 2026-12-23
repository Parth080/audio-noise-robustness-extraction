"""Kathbath (Hindi, Marathi read speech) -> manifest rows.

Kathbath's validation speakers partly overlap its training speakers, while its
sentences do not overlap. Splits:
- test  = all official-valid rows (about 20 speakers per language, both genders)
- train/devel = official-train rows from speakers NOT in the test set; a seeded 10%
  of those speakers go to devel
Official-train rows from test speakers are dropped, so test speakers are unseen.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from anr.data.splits import assign_groups
from anr.metrics import normalize_text

SPLIT_VERSION = "kathbath-split-v2"
LANGS = {"hindi": "hi", "marathi": "mr"}
DEVEL_SPEAKER_FRACTION = 0.1


def iter_parquet(raw_dir: Path, lang: str, with_audio: bool = False):
    """Yield (relpath, row) for each row of the downloaded shards of one language."""
    cols = ["fname", "text", "duration", "gender", "speaker_id"] + (["audio_filepath"] if with_audio else [])
    for path in sorted((raw_dir / lang).glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=cols):
            for row in batch.to_pylist():
                yield f"{lang}/{path.name}", row


def load_rows(raw_dir: Path, with_audio_stats: bool = True) -> list[dict]:
    rows = []
    for lang, code in LANGS.items():
        for relpath, r in iter_parquet(raw_dir, lang, with_audio=with_audio_stats):
            official = "valid" if "/valid-" in relpath else "train"
            spk = f"kathbath-{code}-{r['speaker_id']}"
            row = {
                "task": "asr",
                "lang": code,
                "source": "kathbath",
                "utt_id": f"kathbath-{code}-{Path(r['fname']).stem}",
                "sentence_id": f"kathbath-{code}-{normalize_text(r['text'])}",
                "speaker_id": spk,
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


def assign_splits(rows: list[dict], seed: int) -> tuple[list[dict], dict]:
    test_speakers = {r["speaker_id"] for r in rows if r["official_split"] == "valid"}
    train_speakers = {r["speaker_id"] for r in rows if r["official_split"] == "train"} - test_speakers
    devel = assign_groups(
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
            split = devel[r["speaker_id"]]
        kept.append({**r, "split": split, "split_version": SPLIT_VERSION})
    # Guard: the same sentence text must not cross splits (Kathbath reuses prompts across speakers).
    by_text: dict[str, set[str]] = {}
    for r in kept:
        by_text.setdefault(r["sentence_id"], set()).add(r["split"])
    final = []
    for r in kept:
        splits = by_text[r["sentence_id"]]
        if len(splits) > 1 and r["split"] != "train":
            dropped[f"{r['lang']}_{r['split']}_text_also_in_other_split"] += 1
            continue
        final.append(r)
    stats = {
        "n_input": len(rows),
        "n_kept": len(final),
        "dropped": dict(dropped),
        "rows_per_split": {
            f"{lang}/{s}": n
            for (lang, s), n in sorted(Counter((r["lang"], r["split"]) for r in final).items())
        },
        "speakers_per_split": {
            f"{lang}/{s}": n
            for (lang, s), n in sorted(
                Counter(
                    (r["lang"], r["split"])
                    for r in {(r["speaker_id"], r["lang"], r["split"]): r for r in final}.values()
                ).items()
            )
        },
        "gender_per_split": {
            f"{lang}/{s}/{g}": n
            for (lang, s, g), n in sorted(
                Counter((r["lang"], r["split"], r["gender"]) for r in final).items()
            )
        },
    }
    return final, stats
