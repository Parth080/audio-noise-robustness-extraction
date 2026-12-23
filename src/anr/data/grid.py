"""Frozen evaluation grid: every selected utterance x every SNR tier.

For each utterance, one noise clip and one offset are chosen (seeded by the
utterance id) and reused at every SNR tier, so tiers differ only in noise level.
Noise comes from the noise split matching the utterance split (test -> fold 5).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from anr.mixing import SNR_GRID, SNR_GRID_VERSION, RejectedInput, derive_seed, mix_at_snr, pick_offset

GRID_VERSION = "grid-v1"


def select_utterances(rows: list[dict], seed: int, per_speaker_cap: dict[str, int | None]) -> list[dict]:
    """Deterministically keep at most `cap` utterances per speaker, per source (None = no cap)."""
    by_spk: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_spk[(r["source"], r["speaker_id"])].append(r)
    out = []
    for (source, _), rs in sorted(by_spk.items()):
        cap = per_speaker_cap.get(source)
        rs = sorted(rs, key=lambda r: derive_seed(seed, "grid-select", r["utt_id"]))
        out += rs if cap is None else rs[:cap]
    return sorted(out, key=lambda r: r["utt_id"])


def build_grid(
    utts: list[dict],
    speech: dict[str, np.ndarray],
    noise_rows: list[dict],
    noise_audio: dict[str, np.ndarray],
    seed: int,
) -> list[dict]:
    """One row per (utterance, SNR tier) with noise id, offset, achieved SNR and gain.

    `noise_audio` maps noise audio_relpath -> trimmed canonical clip (esc50.load_noise).
    """
    pools: dict[str, list[dict]] = defaultdict(list)
    for n in noise_rows:
        if n["status"] == "ok":
            pools[n["split"]].append(n)
    for p in pools.values():
        p.sort(key=lambda n: n["noise_id"])
    rows = []
    for u in utts:
        pool = pools[u["split"]]
        noise = pool[derive_seed(seed, "noise-pick", u["utt_id"]) % len(pool)]
        nid = noise["noise_id"]
        clip = noise_audio[noise["audio_relpath"]]
        x = speech[u["audio_relpath"]]
        mix_seed = derive_seed(seed, u["utt_id"], nid)
        offset = pick_offset(len(clip), len(x), mix_seed)
        for snr in SNR_GRID:
            base = {
                "grid_id": f"{u['utt_id']}@{'clean' if snr is None else f'{snr:g}dB'}",
                "utt_id": u["utt_id"],
                "split": u["split"],
                "source": u["source"],
                "lang": u["lang"],
                "task": u["task"],
                "snr_tier": "clean" if snr is None else f"{snr:g}",
                "target_snr_db": snr,
                "noise_id": None if snr is None else nid,
                "noise_category": None if snr is None else noise["category"],
                "noise_group": None if snr is None else noise["category_group"],
                "seed": mix_seed,
                "n_samples": len(x),
                "snr_grid_version": SNR_GRID_VERSION,
                "grid_version": GRID_VERSION,
            }
            try:
                _, info = mix_at_snr(x, None if snr is None else clip, snr, mix_seed, offset)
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
