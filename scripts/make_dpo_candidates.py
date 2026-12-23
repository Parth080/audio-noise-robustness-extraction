"""Generate rejected-candidate transcripts for DPO with the current (SFT) ASR adapter.

Usage:
  python scripts/make_dpo_candidates.py --adapter <sft adapter> --audio artifacts/packed/data/audio --out data/dpo

Writes:
  speech.jsonl  train-split utterances NOT used in SFT training, each rendered clean or mixed with
                train-fold noise at 5 or 0 dB (seeded); records the mix recipe and the adapter's output
  noise.jsonl   train-fold noise-only clips and the adapter's output on them (no speech present)
Training rebuilds every clip from the recorded recipe, so only text is stored here.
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

CONDITIONS = (("clean", None, 0.2), ("5", 5.0, 0.4), ("0", 0.0, 0.4))
DPO_SEED = 1


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", default="data/dpo")
    ap.add_argument("--sft-config", default="configs/train_asr.yaml")
    ap.add_argument("--per-source", default="slurp=1500,kathbath=1500")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    utts = read_jsonl(Path("data/manifests/utterances.jsonl"))
    sft_cfg = yaml.safe_load(Path(args.sft_config).read_text())
    used = {u["utt_id"] for u in select_train(utts, sft_cfg["train"]["sources"], sft_cfg["seed"])}
    unused = [u for u in utts if u["split"] == "train" and u["utt_id"] not in used]
    caps = {k: int(v) for k, v in (x.split("=") for x in args.per_source.split(","))}
    pool = select_train(unused, caps, DPO_SEED)
    noise_rows = [
        n
        for n in read_jsonl(Path("data/manifests/noise.jsonl"))
        if n["split"] == "train" and n["status"] == "ok"
    ]
    noise_ids = sorted(n["noise_id"] for n in noise_rows)

    device, dtype, _ = pick_device_and_dtype()
    asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter, merge_adapter=True)
    store = PackedStore(Path(args.audio))
    noise = store.load_noise_many(noise_ids)

    specs = []
    for u in pool:
        rng = np.random.default_rng(derive_seed(DPO_SEED, "dpo-cond", u["utt_id"]))
        name, snr, _ = CONDITIONS[rng.choice(len(CONDITIONS), p=[c[2] for c in CONDITIONS])]
        nid = None if snr is None else noise_ids[int(rng.integers(len(noise_ids)))]
        specs.append(
            {
                "utt_id": u["utt_id"],
                "lang": u["lang"],
                "source": u["source"],
                "condition": name,
                "snr_db": snr,
                "noise_id": nid,
                "seed": derive_seed(DPO_SEED, "dpo-mix", u["utt_id"]),
            }
        )
    speech = store.load_many([s["utt_id"] for s in specs])
    rows = []
    for lang in sorted({s["lang"] for s in specs}):
        group = [s for s in specs if s["lang"] == lang]
        for i in range(0, len(group), args.batch_size):
            batch = group[i : i + args.batch_size]
            audios = []
            for s in batch:
                x = speech[s["utt_id"]]
                if s["snr_db"] is None:
                    audios.append(x)
                    s["offset"] = None
                    continue
                s["offset"] = pick_offset(len(noise[s["noise_id"]]), len(x), s["seed"])
                audios.append(mix_at_snr(x, noise[s["noise_id"]], s["snr_db"], s["seed"], s["offset"])[0])
            texts, _ = asr.transcribe(audios, lang, Decoding())
            rows += [{**s, "hyp": t} for s, t in zip(batch, texts, strict=True)]
        print(f"{lang}: {len(group)} speech candidates", flush=True)
    (out / "speech.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    nrows = []
    for i in range(0, len(noise_ids), args.batch_size):
        batch = noise_ids[i : i + args.batch_size]
        texts, _ = asr.transcribe([noise[n] for n in batch], "en", Decoding())
        nrows += [{"noise_id": n, "lang": "en", "hyp": t} for n, t in zip(batch, texts, strict=True)]
    (out / "noise.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in nrows), encoding="utf-8"
    )
    meta = {
        "adapter": args.adapter,
        "model_revision": MODEL_REVISION,
        "merged_adapter": True,
        "dpo_seed": DPO_SEED,
        "conditions": CONDITIONS,
        "n_speech": len(rows),
        "n_noise": len(nrows),
        "excluded_sft_utterances": len(used),
    }
    (out / "candidates_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
