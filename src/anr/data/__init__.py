"""Corpus loaders, split assignment, and manifest construction.

Modules:
- `slurp`, `kathbath`, `esc50`: turn each raw corpus into manifest rows and assign splits.
- `splits`: seeded group-level split assignment and leakage checks shared by the loaders.
- `grid`: the frozen evaluation grid (utterance x SNR tier, with a fixed noise clip and offset).
- `store`: decode manifest audio references from the raw corpora.
- `pack`: pack referenced audio into parquet shards and read it back (`PackedStore`).

`scripts/build_manifests.py` ties these together; `scripts/pack_audio.py` packs the audio.
"""
