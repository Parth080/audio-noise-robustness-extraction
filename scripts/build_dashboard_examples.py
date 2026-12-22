"""Rebuild selected training and held-out listening clips from their recorded recipes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from anr.audio import SAMPLE_RATE
from anr.data.pack import PackedStore
from anr.mixing import derive_seed, mix_at_snr

LORA_RUN = "lora-mix-20261220T153615Z"
DPO_RUN = "dpo-whisper-20261221T065756Z"
HF_REPO = "Parth0124/audio-noise-robustness-extraction"
LORA_DATA_REVISION = "ccc99675e74c2b61531b0e0a253ee62daa2bcc7e"
DPO_PAIR = "fix-slurp-13220-22241"
GRID_EXAMPLES = {
    "test-engine": "slurp-1252-25766@0dB",
    "test-engine-clean": "slurp-1252-25766@clean",
    "test-rain": "slurp-13693-10334@5dB",
}
UNUSED_SPEECH = {
    "hi": ("Hindi", "kathbath-hi-844424930524026-252-f", 0.0, 170.0, 82.0),
    "mr": ("Marathi", "kathbath-mr-844424932478962-1106-f", 5.0, 850.0, 118.0),
}


def records(content: bytes, key: str) -> dict:
    return {row[key]: row for row in map(json.loads, content.splitlines())}


def require_digest(content: bytes, expected: str, label: str) -> None:
    if not hashlib.sha256(content).hexdigest().startswith(expected):
        raise ValueError(f"{label} differs from the recorded experiment input")


def new_background(length: int, seed: int, cutoff_hz: float, hum_hz: float) -> np.ndarray:
    """Generate steady non-speech noise with a low rumble and a faint motor hum."""
    rng = np.random.default_rng(seed)
    frequency = np.fft.rfftfreq(length, 1 / SAMPLE_RATE)
    spectrum = np.fft.rfft(rng.standard_normal(length))
    shape = frequency / (frequency + 30.0) / (1 + (frequency / cutoff_hz) ** 2)
    noise = np.fft.irfft(spectrum * shape, n=length)
    time = np.arange(length) / SAMPLE_RATE
    hum = np.sin(2 * np.pi * hum_hz * time) + 0.3 * np.sin(4 * np.pi * hum_hz * time)
    return ((noise + 0.25 * noise.std() * hum) * (1 + 0.12 * np.sin(2 * np.pi * 0.65 * time))).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=Path("artifacts/packed/data/audio"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/hf"))
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    manifests = Path("data/manifests")
    noise_bytes = (manifests / "noise.jsonl").read_bytes()
    noise_meta = records(noise_bytes, "noise_id")
    utts = records((manifests / "utterances.jsonl").read_bytes(), "utt_id")
    grid = records((manifests / "grid_test.jsonl").read_bytes(), "grid_id")
    lora_root = args.artifacts / "adapters" / LORA_RUN
    lora_run = json.loads((lora_root / "run.json").read_text())
    first = json.loads((lora_root / "first_batch.json").read_text())
    archived_manifest = hf_hub_download(HF_REPO, "data/manifests/utterances.jsonl", revision=LORA_DATA_REVISION)
    historic = Path(archived_manifest).read_bytes()
    require_digest(historic + noise_bytes, lora_run["manifest_sha16"], "LoRA manifest")
    train = records(historic, "utt_id")
    train_id = first["utt_id"]
    train_snr, train_noise = first["mix"]
    if train[train_id]["split"] != "train" or noise_meta[train_noise]["split"] != "train":
        raise ValueError("The logged LoRA clip must use training speech and training noise")
    seed = derive_seed(lora_run["config"]["mix"]["seed"], "train-mix-offset", "0", train_id, train_noise)

    pairs_bytes = Path("data/dpo/pairs.jsonl").read_bytes()
    dpo_run = json.loads((args.artifacts / "adapters" / DPO_RUN / "run.json").read_text())
    require_digest(pairs_bytes, dpo_run["pairs_sha16"], "DPO preference pairs")
    pairs = records(pairs_bytes, "pair_id")
    pair = pairs[DPO_PAIR]
    dpo = pair["audio"]
    if dpo["kind"] != "speech" or utts[dpo["utt_id"]]["split"] != "train" or noise_meta[dpo["noise_id"]]["split"] != "train":
        raise ValueError("The DPO example must use training speech and training noise")

    store = PackedStore(args.audio)
    result = []
    output = args.artifacts / "dashboard_examples"
    output.mkdir(parents=True, exist_ok=True)

    def save(key: str, title: str, reference: str | None, audio: np.ndarray, provenance: dict,
             lang: str = "en") -> None:
        path = output / f"{key}.wav"
        sf.write(path, audio, SAMPLE_RATE, subtype="FLOAT")
        replay, rate = sf.read(path, dtype="float32")
        if rate != SAMPLE_RATE or not np.array_equal(replay, audio):
            raise ValueError(f"WAV changed the experiment samples in {key}")
        result.append({"id": key, "title": title, "reference": reference, "lang": lang,
                       "seconds": round(len(audio) / SAMPLE_RATE, 2), **provenance})

    def speech(utt_id: str, nid: str | None, snr: float | None, seed: int, offset: int | None = None):
        voice = store.load_many([utt_id])[utt_id]
        noise = store.load_noise_many([nid])[nid] if nid else None
        return mix_at_snr(voice, noise, snr, seed, offset)

    devel = records((manifests / "grid_devel.jsonl").read_bytes(), "grid_id")
    candidates = records(Path("data/dpo/speech.jsonl").read_bytes(), "utt_id")
    used = {r["utt_id"] for r in (*grid.values(), *devel.values())}
    used.update(candidates)
    used.update(p["audio"]["utt_id"] for p in pairs.values() if p["audio"]["kind"] == "speech")
    for log in (args.artifacts.parent / "runs").glob("*/predictions.jsonl"):
        with log.open() as stream:
            used.update(row["utt_id"] for row in map(json.loads, stream) if row.get("utt_id"))
    clean_examples = []
    for lang, (name, utt_id, snr, cutoff_hz, hum_hz) in UNUSED_SPEECH.items():
        row = utts[utt_id]
        if (row["source"] != "kathbath" or row["lang"] != lang or row["split"] != "test"
                or train[utt_id]["split"] != "test" or utt_id in used):
            raise ValueError(f"{utt_id} is not unused speech from the Kathbath test pool")
        voice = store.load_many([utt_id])[utt_id]
        provenance = {"split": "test", "utt_id": utt_id, "noise_id": None, "evaluation_grid": None}
        new_seed = derive_seed(0, "unused-dashboard-background", utt_id)
        background = new_background(len(voice), new_seed, cutoff_hz, hum_hz)
        noisy, mix = mix_at_snr(voice, background, snr, new_seed)
        if abs(mix.achieved_snr_db - snr) > 1e-3:
            raise ValueError(f"{utt_id} did not reach its requested noise level")
        save(f"unused-{lang}-noisy", f"Unused {name} · background noise · {snr:g} dB", row["text"], noisy,
             {**provenance, "noise_source": "synthetic", "noise_seed": new_seed, **mix.to_dict()}, lang=lang)
        clean_examples.append((f"unused-{lang}", f"Unused {name} · clean reference", row["text"], voice, provenance, lang))
    for example in clean_examples:
        save(*example)

    audio, mix = speech(train_id, train_noise, train_snr, seed)
    save("train-lora", "LoRA training · rooster · 0 dB", train[train_id]["text"], audio,
         {"split": "train", "run": LORA_RUN, "utt_id": train_id, "noise_id": train_noise, **mix.to_dict()})
    audio, mix = speech(dpo["utt_id"], dpo["noise_id"], dpo["snr_db"], dpo["seed"], dpo["offset"])
    save("train-dpo", "DPO training · engine · 0 dB", pair["chosen"], audio,
         {"split": "train", "pair_id": DPO_PAIR, "noise_id": dpo["noise_id"], **mix.to_dict()})

    for key, grid_id in GRID_EXAMPLES.items():
        row = grid[grid_id]
        if row["status"] != "ok" or row["split"] != "test" or row["lang"] != "en":
            raise ValueError(f"{grid_id} is not an English held-out benchmark entry")
        nid, snr = row["noise_id"], row["target_snr_db"]
        audio, mix = speech(row["utt_id"], nid, snr, row["seed"], row["noise_offset"])
        if nid and (noise_meta[nid]["split"] != "test" or abs(mix.achieved_snr_db - row["achieved_snr_db"]) > 1e-3):
            raise ValueError(f"{grid_id} did not reproduce its held-out noise level")
        name = f"Held-out test · {row['noise_category']} · {snr:g} dB" if nid else "Held-out test · same sentence, clean"
        save(key, name, utts[row["utt_id"]]["text"], audio,
             {"split": "test", "grid_id": grid_id, "noise_id": nid, **mix.to_dict()})

    engine = grid[GRID_EXAMPLES["test-engine"]]["noise_id"]
    save("test-engine-only", "Held-out test · engine only", None, store.load_noise_many([engine])[engine],
         {"split": "test", "noise_id": engine})
    (output / "index.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for example in result:
        print(f"{example['id']} · {example['seconds']:.2f} s · {example['reference'] or 'No speech'}")


if __name__ == "__main__":
    main()
