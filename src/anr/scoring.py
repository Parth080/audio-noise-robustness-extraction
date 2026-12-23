"""Aggregate per-example ASR predictions into corpus metrics (shared by eval and rescore).

Each prediction is a dict with keys status, source, lang, snr_tier, noise_group, ref, hyp
(one line of a run's predictions.jsonl). Only rows with status "ok" are scored.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from anr.metrics import METRICS_VERSION, NORM_VERSION, char_edits, normalize_text, word_edits


def aggregate(preds: list[dict]) -> list[dict]:
    """Corpus WER/CER per (source, lang, SNR tier), overall and per noise group, in sorted order."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for p in preds:
        if p["status"] != "ok":
            continue
        groups[("tier", p["source"], p["lang"], p["snr_tier"], "all")].append(p)
        if p["noise_group"]:
            groups[("noise_group", p["source"], p["lang"], p["snr_tier"], p["noise_group"])].append(p)
    rows = []
    for (kind, source, lang, tier, ng), ps in sorted(groups.items()):
        refs, hyps = [p["ref"] for p in ps], [p["hyp"] for p in ps]
        w, c = word_edits(refs, hyps, lang), char_edits(refs, hyps, lang)
        rows.append(
            {
                "slice": kind,
                "source": source,
                "lang": lang,
                "snr_tier": tier,
                "noise_group": ng,
                "n": len(ps),
                "wer": w.rate,
                "cer": c.rate,
                "word_S": w.substitutions,
                "word_D": w.deletions,
                "word_I": w.insertions,
                "ref_words": w.ref_len,
                "char_S": c.substitutions,
                "char_D": c.deletions,
                "char_I": c.insertions,
                "ref_chars": c.ref_len,
                "empty_hyp": sum(not normalize_text(p["hyp"], lang) for p in ps),
                "metric_version": METRICS_VERSION,
                "norm_version": NORM_VERSION,
            }
        )
    return rows


def write_metrics(preds: list[dict], out: Path, run_id: str) -> tuple[list[dict], dict]:
    """Write metrics.csv and metrics.json for a run directory. Returns (slices, status counts)."""
    metrics = aggregate(preds)
    if not metrics:
        raise ValueError("no predictions with status 'ok' to score")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    status_counts = dict(Counter(p["status"] for p in preds))
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status_counts": status_counts,
                "norm_version": NORM_VERSION,
                "metric_version": METRICS_VERSION,
                "slices": metrics,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return metrics, status_counts
