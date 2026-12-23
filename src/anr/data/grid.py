"""Frozen evaluation grid: every selected utterance x every SNR tier.

For each utterance, one noise clip and one offset are chosen (seeded by the
utterance id) and reused at every SNR tier, so tiers differ only in noise level.
Noise comes from the noise split matching the utterance split (test -> fold 5).
Each grid row records the seed, offset and gain, so any mixture can be replayed
exactly with `anr.mixing.mix_at_snr`.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from anr.mixing import SNR_GRID, SNR_GRID_VERSION, RejectedInput, derive_seed, mix_at_snr, pick_offset

GRID_VERSION = "grid-v1"


def select_utterances(rows: list[dict], seed: int, per_speaker_cap: dict[str, int | None]) -> list[dict]:
    """Deterministically keep at most `cap` utterances per speaker, per source (None = no cap).

    Which utterances survive depends only on the seed and utterance ids, not on input order.
    Returns the kept rows sorted by `utt_id`.
    """
    by_speaker: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_speaker[(r["source"], r["speaker_id"])].append(r)
    out = []
    for (source, _), speaker_rows in sorted(by_speaker.items()):
        cap = per_speaker_cap.get(source)
        speaker_rows = sorted(speaker_rows, key=lambda r: derive_seed(seed, "grid-select", r["utt_id"]))
        out += speaker_rows if cap is None else speaker_rows[:cap]
    return sorted(out, key=lambda r: r["utt_id"])


def build_grid(
    utts: list[dict],
    speech: dict[str, np.ndarray],
    noise_rows: list[dict],
    noise_audio: dict[str, np.ndarray],
    seed: int,
) -> list[dict]:
    """One row per (utterance, SNR tier) with noise id, offset, achieved SNR and gain.

    `speech` maps utterance audio_relpath -> canonical clip; `noise_audio` maps noise
    audio_relpath -> trimmed canonical clip (`esc50.load_noise`). Only noise rows with
    status "ok" are used. Mixes that `mix_at_snr` refuses are kept as rejected rows.
    """
    pools: dict[str, list[dict]] = defaultdict(list)
    for n in noise_rows:
        if n["status"] == "ok":
            pools[n["split"]].append(n)
    for pool in pools.values():
        pool.sort(key=lambda n: n["noise_id"])
    rows = []
    for u in utts:
        pool = pools[u["split"]]
        if not pool:
            raise ValueError(f"no usable noise clips in split {u['split']!r} for {u['utt_id']}")
        noise = pool[derive_seed(seed, "noise-pick", u["utt_id"]) % len(pool)]
        noise_id = noise["noise_id"]
        clip = noise_audio[noise["audio_relpath"]]
        x = speech[u["audio_relpath"]]
        mix_seed = derive_seed(seed, u["utt_id"], noise_id)
        offset = pick_offset(len(clip), len(x), mix_seed)
        for snr in SNR_GRID:
            clean = snr is None
            base = {
                "grid_id": f"{u['utt_id']}@{'clean' if clean else f'{snr:g}dB'}",
                "utt_id": u["utt_id"],
                "split": u["split"],
                "source": u["source"],
                "lang": u["lang"],
                "task": u["task"],
                "snr_tier": "clean" if clean else f"{snr:g}",
                "target_snr_db": snr,
                "noise_id": None if clean else noise_id,
                "noise_category": None if clean else noise["category"],
                "noise_group": None if clean else noise["category_group"],
                "seed": mix_seed,
                "n_samples": len(x),
                "snr_grid_version": SNR_GRID_VERSION,
                "grid_version": GRID_VERSION,
            }
            try:
                _, info = mix_at_snr(x, None if clean else clip, snr, mix_seed, offset)
            except RejectedInput as e:
                rows.append({**base, "status": "rejected", "reject_reason": str(e)})
                continue
            rows.append(
                {
                    **base,
                    "status": "ok",
                    "reject_reason": None,
                    "noise_offset": info.noise_offset,
                    "noise_repeated": info.noise_repeated,
                    "achieved_snr_db": None
                    if info.achieved_snr_db is None
                    else round(info.achieved_snr_db, 4),
                    "gain": round(info.gain, 6),
                    "mix_version": info.mix_version,
                }
            )
    return rows
