"""Generate candidate transcripts for DPO with the SFT ASR adapter.

Usage:
  python scripts/make_dpo_candidates.py --adapter <sft adapter dir> \\
      --audio artifacts/packed/data/audio --out data/dpo

Writes to `--out`:
  speech.jsonl          train-split utterances NOT used in SFT training, each rendered clean or
                        mixed with train-fold noise at 5 or 0 dB (seeded); records the mix recipe
                        and the adapter's transcript
  noise.jsonl           train-fold noise-only clips and the adapter's transcript (no speech present)
  candidates_meta.json  adapter, seed, condition mix and counts

Only text and mix recipes are stored; the DPO trainer rebuilds every clip from its recipe.
scripts/build_dpo_pairs.py turns these candidates into preference pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from anr.asr import Decoding, WhisperASR, pick_device_and_dtype
from anr.asr_config import MODEL, MODEL_REVISION
from anr.data.pack import PackedStore
from anr.mixing import derive_seed, mix_at_snr, pick_offset
from anr.train_data import select_train

# (name, SNR in dB or None for clean, probability). Most candidates are noisy, so bad outputs
# (which become speech_fix pairs in build_dpo_pairs.py) are common.
CONDITIONS = (("clean", None, 0.2), ("5", 5.0, 0.4), ("0", 0.0, 0.4))
DPO_SEED = 1


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def parse_caps(spec: str) -> dict[str, int]:
    """'slurp=1500,kathbath=1500' -> {'slurp': 1500, 'kathbath': 1500}."""
    try:
        return {k: int(v) for k, v in (item.split("=") for item in spec.split(","))}
    except ValueError:
        raise SystemExit(f"--per-source must look like 'slurp=1500,kathbath=1500', got {spec!r}") from None


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate DPO candidate transcripts with the SFT adapter.")
    ap.add_argument("--adapter", required=True, help="SFT LoRA adapter dir")
    ap.add_argument("--audio", required=True, help="packed audio dir (data/audio of the packed dataset)")
    ap.add_argument("--out", default="data/dpo", help="output dir")
    ap.add_argument(
        "--sft-config",
        default="configs/train_asr.yaml",
        help="SFT training config; its training utterances are excluded from the candidates",
    )
    ap.add_argument(
        "--per-source",
        default="slurp=1500,kathbath=1500",
        help="utterances to draw per source, split evenly over its languages",
    )
    ap.add_argument("--batch-size", type=int, default=16, help="clips per transcription batch")
    ap.add_argument("--manifests", default="data/manifests", help="dir with utterances.jsonl and noise.jsonl")
    args = ap.parse_args()
    caps = parse_caps(args.per_source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifests = Path(args.manifests)

    utts = read_jsonl(manifests / "utterances.jsonl")
    sft_cfg = yaml.safe_load(Path(args.sft_config).read_text(encoding="utf-8"))
    used_in_sft = {u["utt_id"] for u in select_train(utts, sft_cfg["train"]["sources"], sft_cfg["seed"])}
    unused = [u for u in utts if u["split"] == "train" and u["utt_id"] not in used_in_sft]
    pool = select_train(unused, caps, DPO_SEED)
    noise_ids = sorted(
        n["noise_id"]
        for n in read_jsonl(manifests / "noise.jsonl")
        if n["split"] == "train" and n["status"] == "ok"
    )

    device, dtype, _ = pick_device_and_dtype()
    asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter, merge_adapter=True)
    store = PackedStore(Path(args.audio))
    noise = store.load_noise_many(noise_ids)

    # Seeded per utterance, so each recipe is independent of pool order and batch size.
    specs = []
    for u in pool:
        rng = np.random.default_rng(derive_seed(DPO_SEED, "dpo-cond", u["utt_id"]))
        name, snr, _ = CONDITIONS[rng.choice(len(CONDITIONS), p=[c[2] for c in CONDITIONS])]
        noise_id = None if snr is None else noise_ids[int(rng.integers(len(noise_ids)))]
        specs.append(
            {
                "utt_id": u["utt_id"],
                "lang": u["lang"],
                "source": u["source"],
                "condition": name,
                "snr_db": snr,
                "noise_id": noise_id,
                "seed": derive_seed(DPO_SEED, "dpo-mix", u["utt_id"]),
            }
        )
    speech = store.load_many([s["utt_id"] for s in specs])

    rows = []
    for lang in sorted({s["lang"] for s in specs}):  # one language per batch: Whisper is told the language
        group = [s for s in specs if s["lang"] == lang]
        for i in range(0, len(group), args.batch_size):
            batch = group[i : i + args.batch_size]
            audios = []
            for s in batch:
                clip = speech[s["utt_id"]]
                if s["snr_db"] is None:
                    s["offset"] = None
                    audios.append(clip)
                    continue
                # Record the noise offset so the trainer can rebuild exactly this mixture.
                s["offset"] = pick_offset(len(noise[s["noise_id"]]), len(clip), s["seed"])
                audios.append(mix_at_snr(clip, noise[s["noise_id"]], s["snr_db"], s["seed"], s["offset"])[0])
            texts, _ = asr.transcribe(audios, lang, Decoding())
            rows += [{**s, "hyp": t} for s, t in zip(batch, texts, strict=True)]
        print(f"{lang}: {len(group)} speech candidates", flush=True)
    write_jsonl(out / "speech.jsonl", rows)

    # Noise-only clips are decoded as English, matching scripts/transcribe_noise.py.
    noise_rows = []
    for i in range(0, len(noise_ids), args.batch_size):
        batch = noise_ids[i : i + args.batch_size]
        texts, _ = asr.transcribe([noise[n] for n in batch], "en", Decoding())
        noise_rows += [{"noise_id": n, "lang": "en", "hyp": t} for n, t in zip(batch, texts, strict=True)]
    write_jsonl(out / "noise.jsonl", noise_rows)

    meta = {
        "adapter": args.adapter,
        "model_revision": MODEL_REVISION,
        "merged_adapter": True,
        "dpo_seed": DPO_SEED,
        "conditions": CONDITIONS,
        "n_speech": len(rows),
        "n_noise": len(noise_rows),
        "excluded_sft_utterances": len(used_in_sft),
    }
    (out / "candidates_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
