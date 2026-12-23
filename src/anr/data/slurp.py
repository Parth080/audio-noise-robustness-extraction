"""SLURP (English spoken commands) -> manifest rows.

Reads `train/devel/test.jsonl` and `metadata.json` (speaker of each recording) plus the
`slurp_real/` audio that `scripts/download_data.py slurp` places under `<raw>/slurp/`.

SLURP's official splits are sentence-disjoint but NOT speaker-disjoint: most test
speakers also appear in train. To get both, we keep the official sentence split and
assign every speaker to one split. A recording is kept only if its sentence split and
its speaker split agree. Only close-talk (headset) recordings are used, as the clean
source for controlled noise mixing; far-field recordings already contain room noise
and reverberation.

Intent labels are built as `<scenario>_<action>`, SLURP's own intent definition. The raw
`intent` field disagrees with that for 229 of 16,521 records (it holds only the action,
e.g. "query" for weather_query); it is kept as `intent_raw`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from anr.data.splits import assign_groups
from anr.metrics import normalize_text

SLOT_RE = re.compile(r"\[\s*([^:\]]+?)\s*:\s*([^\]]*?)\s*\]")
OFFICIAL_SPLITS = ("train", "devel", "test")
SPEAKER_FRACTIONS = {"train": 0.6, "devel": 0.15, "test": 0.25}
SPLIT_VERSION = "slurp-split-v1"
LABEL_VERSION = "slurp-labels-v2"  # v2: intent = scenario_action (229 raw records hold only the action)


def parse_annotation(annotation: str) -> list[dict]:
    """'wake me up at [time : seven am]' -> [{'type': 'time', 'value': 'seven am'}].

    Raises ValueError if any bracket is not a well-formed `[type : value]` slot.
    """
    slots = [{"type": t.strip(), "value": v.strip()} for t, v in SLOT_RE.findall(annotation)]
    if annotation.count("[") != len(slots):
        raise ValueError(f"unparsed slot annotation: {annotation!r}")
    return slots


def load_rows(raw_dir: Path) -> list[dict]:
    """One row per headset recording, with the official sentence split and speaker.

    `audio_relpath` is relative to `raw_dir`.
    """
    meta = json.loads((raw_dir / "metadata.json").read_text(encoding="utf-8"))
    rows = []
    for official in OFFICIAL_SPLITS:
        with (raw_dir / f"{official}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                recording_meta = meta[str(record["slurp_id"])]["recordings"]
                for rec in record["recordings"]:
                    if not rec["file"].endswith("-headset.flac"):
                        continue
                    m = recording_meta[rec["file"]]
                    rows.append(
                        {
                            "task": "slu",
                            "lang": "en",
                            "source": "slurp",
                            "utt_id": f"slurp-{record['slurp_id']}-{m['recid']}",
                            "sentence_id": f"slurp-{record['slurp_id']}",
                            "speaker_id": m["usrid"],
                            "audio_relpath": f"slurp_real/{rec['file']}",
                            "official_split": official,
                            "text": record["sentence"],
                            "intent": f"{record['scenario']}_{record['action']}",
                            "intent_raw": record["intent"],
                            "label_version": LABEL_VERSION,
                            "slots": parse_annotation(record["sentence_annotation"]),
                            "label_source": "slurp sentence_annotation (crowdsourced, official release)",
                        }
                    )
    return rows


def assign_splits(rows: list[dict], seed: int) -> tuple[list[dict], dict]:
    """Keep rows whose official sentence split matches their speaker's assigned split.

    Returns (kept rows with `split` and `split_version`, stats with drop reasons and counts).
    """
    speakers = assign_groups((r["speaker_id"] for r in rows), seed, SPEAKER_FRACTIONS, salt="slurp-speaker")
    kept, dropped = [], Counter()
    for r in rows:
        spk_split = speakers[r["speaker_id"]]
        if spk_split == r["official_split"]:
            kept.append({**r, "split": spk_split, "split_version": SPLIT_VERSION})
        else:
            dropped[f"{r['official_split']}_sentence_but_{spk_split}_speaker"] += 1
    # The same sentence text can appear under different SLURP ids; keep it in train only.
    train_texts = {normalize_text(r["text"]) for r in kept if r["split"] == "train"}
    deduped = []
    for r in kept:
        if r["split"] != "train" and normalize_text(r["text"]) in train_texts:
            dropped[f"{r['split']}_text_also_in_train"] += 1
        else:
            deduped.append(r)
    stats = {
        "n_input": len(rows),
        "n_kept": len(deduped),
        "dropped": dict(dropped),
        "speakers_per_split": dict(Counter(speakers.values())),
        "rows_per_split": dict(Counter(r["split"] for r in deduped)),
    }
    return deduped, stats
