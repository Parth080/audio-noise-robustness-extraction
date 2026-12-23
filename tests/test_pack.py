"""Packing audio into parquet shards and reading it back bit-exactly."""

import hashlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from anr.audio import load_audio
from anr.data import pack as pack_mod
from anr.data.pack import PackedStore, pack

SR = 16_000


def _sha16(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


@pytest.fixture
def raw(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "raw"
    (root / "slurp").mkdir(parents=True)
    (root / "esc50").mkdir()
    (root / "kathbath").mkdir()
    items = []
    for i in range(3):  # FLAC files kept byte-for-byte
        p = root / "slurp" / f"a{i}.flac"
        sf.write(p, (0.1 * rng.standard_normal(SR)).astype(np.float32), SR, subtype="PCM_16")
        items.append(
            {
                "id": f"s{i}",
                "source": "slurp",
                "split": "test",
                "audio_relpath": f"slurp/a{i}.flac",
                "source_digest": _sha16(p.read_bytes()),
            }
        )
    w = root / "esc50" / "n.wav"  # WAV at 44.1 kHz, re-encoded losslessly
    sf.write(w, (0.1 * rng.standard_normal(44_100)).astype(np.float32), 44_100, subtype="PCM_16")
    items.append(
        {
            "id": "n0",
            "source": "esc50",
            "split": "test",
            "audio_relpath": "esc50/n.wav",
            "source_digest": _sha16(w.read_bytes()),
        }
    )
    blobs = []  # parquet-embedded FLAC (Kathbath layout)
    for i in range(2):
        f = root / "tmp.flac"
        sf.write(f, (0.1 * rng.standard_normal(SR)).astype(np.float32), SR, subtype="PCM_16")
        b = f.read_bytes()
        blobs.append({"fname": f"k{i}.flac", "audio_filepath": {"bytes": b, "path": f"k{i}.flac"}})
        items.append(
            {
                "id": f"k{i}",
                "source": "kathbath",
                "split": "train",
                "audio_relpath": f"kathbath/shard.parquet#k{i}.flac",
                "source_digest": _sha16(b),
            }
        )
    pq.write_table(pa.Table.from_pylist(blobs), root / "kathbath" / "shard.parquet")
    return root, items


def test_pack_round_trip_matches_canonical_audio(raw, tmp_path):
    root, items = raw
    index = pack(root, items, tmp_path / "packed", "all")
    assert {r["id"] for r in index} == {i["id"] for i in items}
    store = PackedStore(tmp_path / "packed")
    got = store.load_many([i["id"] for i in items])
    for it in items:
        if "#" not in it["audio_relpath"]:
            assert np.array_equal(got[it["id"]], load_audio(root / it["audio_relpath"]))
    assert len(got["n0"]) == SR  # ESC-50 clip resampled 44.1 kHz -> 16 kHz on load


def test_pack_keeps_original_flac_bytes(raw, tmp_path):
    root, items = raw
    pack(root, items, tmp_path / "packed", "all")
    t = pq.read_table(next((tmp_path / "packed").glob("*.parquet"))).to_pylist()
    by_id = {r["id"]: r for r in t}
    for it in items:
        if it["source"] != "esc50":
            assert _sha16(by_id[it["id"]]["audio"]) == it["source_digest"]


def test_pack_rejects_digest_mismatch(raw, tmp_path):
    root, items = raw
    items[0]["source_digest"] = "0" * 16
    with pytest.raises(ValueError, match="digest mismatch"):
        pack(root, items, tmp_path / "packed", "all")


def test_pack_splits_into_shards(raw, tmp_path, monkeypatch):
    root, items = raw
    monkeypatch.setattr(pack_mod, "SHARD_BYTES", 1)  # force one clip per shard
    index = pack(root, items, tmp_path / "packed", "all")
    assert len({r["shard"] for r in index}) == len(items)
    assert len(PackedStore(tmp_path / "packed")) == len(items)


def test_packed_noise_matches_file_trimming(raw, tmp_path):
    from anr.data.esc50 import load_noise

    root, items = raw
    pack(root, items, tmp_path / "packed", "all")
    got = PackedStore(tmp_path / "packed").load_noise_many(["n0"])["n0"]
    want, _ = load_noise(root / "esc50" / "n.wav")
    assert np.array_equal(got, want)


def test_packed_store_reports_unknown_ids(raw, tmp_path):
    root, items = raw
    pack(root, items, tmp_path / "packed", "all")
    with pytest.raises(KeyError, match="not in packed audio"):
        PackedStore(tmp_path / "packed").load_many(["s0", "missing"])
