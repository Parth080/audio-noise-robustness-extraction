"""Training configs used by published runs must stay byte-identical.

Each run records `config_sha16` (the first 16 hex digits of the config file's SHA-256) in its
run.json, and the trainers refuse to resume a checkpoint whose config hash differs. Editing one
of these files, even a comment, breaks that link to the released adapters: add a new config
file instead.
"""

import hashlib
from pathlib import Path

import pytest

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# config file -> (config_sha16 recorded by the run, released adapter)
PUBLISHED = {
    "train_asr.yaml": ("3bf859212a37e6d7", "lora-mix-20261220T153615Z"),
    "train_slu.yaml": ("80f1698a941541dd", "slu-qwen15-v2-20261220T213649Z"),
    "train_dpo.yaml": ("8749e44c9ad83615", "dpo-whisper-20261221T065756Z"),
    "train_dpo_v2.yaml": ("5e739f2b269e8e1a", "dpo-v2-whisper-20261221T135305Z"),
}


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_published_config_unchanged(name: str) -> None:
    expected, run = PUBLISHED[name]
    actual = hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest()[:16]
    assert actual == expected, f"configs/{name} no longer matches the config recorded by run {run}"
