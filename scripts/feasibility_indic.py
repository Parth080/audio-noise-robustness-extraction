"""Clean-speech feasibility check: Whisper on Indian languages (FLEURS test split).

A one-off pre-study, kept for provenance: it measures corpus WER and CER of the base model
on clean read speech per language, which informed the choice of Hindi and Marathi for the
noise-robustness study. It does not use the manifests (FLEURS, not Kathbath); its
normalizer gives the same result as `anr.metrics.normalize_text` for non-English text.

Downloads one FLEURS test parquet per language from the Hugging Face Hub (google/fleurs)
and the model; HF_TOKEN is used if set. Needs the `model`, `eval` and `analysis` extras.

Usage:
  python scripts/feasibility_indic.py --langs hi mr kn --n 100 --out artifacts/feasibility

Writes <out>/feas-<UTC time>/run.json (settings, revisions, per-language summary) and
<lang>.jsonl (per-utterance references, hypotheses and diagnostics).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import re
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import transformers
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DATASET = "google/fleurs"
SAMPLE_RATE = 16_000

# Short code -> (FLEURS config, Whisper language, prefix of the script's Unicode character names)
LANGS = {
    "hi": ("hi_in", "hindi", "DEVANAGARI"),
    "mr": ("mr_in", "marathi", "DEVANAGARI"),
    "bn": ("bn_in", "bengali", "BENGALI"),
    "as": ("as_in", "assamese", "BENGALI"),
    "gu": ("gu_in", "gujarati", "GUJARATI"),
    "pa": ("pa_in", "punjabi", "GURMUKHI"),
    "ta": ("ta_in", "tamil", "TAMIL"),
    "te": ("te_in", "telugu", "TELUGU"),
    "kn": ("kn_in", "kannada", "KANNADA"),
    "ml": ("ml_in", "malayalam", "MALAYALAM"),
    "ur": ("ur_pk", "urdu", "ARABIC"),
}


def normalize(text: str) -> str:
    """Script-safe normalizer: NFC, lowercase, punctuation/symbols -> space.

    Whisper's BasicTextNormalizer also strips Unicode marks (category M), which
    deletes Indic vowel signs and viramas; this one keeps them.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def script_fraction(text: str, script: str) -> float | None:
    """Fraction of letters/marks whose Unicode name starts with the expected script."""
    chars = [c for c in text if unicodedata.category(c)[0] in "LM"]
    if not chars:
        return None
    return sum(unicodedata.name(c, "").startswith(script) for c in chars) / len(chars)


def max_repeat_run(text: str) -> int:
    """Longest run of the same word repeated back-to-back (a hallucination signal)."""
    words, best, run = text.split(), 0, 0
    for i, w in enumerate(words):
        run = run + 1 if i and w == words[i - 1] else 1
        best = max(best, run)
    return best


def load_samples(config: str, n: int, revision: str) -> tuple[list[dict], str]:
    """First `n` sentences (one recording each) of a FLEURS test split; returns (samples, parquet path)."""
    path = hf_hub_download(
        DATASET,
        f"parquet-data/{config}/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    table = pq.read_table(path, columns=["id", "path", "audio", "transcription"]).to_pylist()
    # FLEURS has several speakers per sentence; keep one recording per sentence id,
    # choosing the lexicographically smallest file path so the pick is deterministic.
    by_id: dict[int, dict] = {}
    for row in sorted(table, key=lambda r: (r["id"], r["path"])):
        by_id.setdefault(row["id"], row)
    rows = [by_id[k] for k in sorted(by_id)][:n]
    out = []
    for r in rows:
        audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)  # downmix to mono
        if sr != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        out.append({"id": int(r["id"]), "path": r["path"], "ref": r["transcription"], "audio": audio})
    return out, path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--langs", nargs="+", choices=list(LANGS), default=list(LANGS), help="language codes (default: all)"
    )
    ap.add_argument("--n", type=int, default=100, help="sentences per language (default: 100)")
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo", help="Whisper model id on the Hub")
    ap.add_argument("--batch-size", type=int, default=8, help="clips per generate() call (default: 8)")
    ap.add_argument(
        "--dtype",
        choices=["float16", "float32"],
        default="float16",
        help="model dtype on GPU/MPS; CPU always uses float32 (default: float16)",
    )
    ap.add_argument("--out", default="artifacts/feasibility", help="parent directory for the run folder")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = getattr(torch, args.dtype) if device != "cpu" else torch.float32
    api = HfApi()
    model_rev = api.model_info(args.model).sha
    data_rev = api.dataset_info(DATASET).sha

    run_id = datetime.now(UTC).strftime("feas-%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model, revision=model_rev)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(args.model, revision=model_rev, dtype=dtype)
        .to(device)
        .eval()
    )

    run = {
        "run_id": run_id,
        "stage": "feasibility_clean_baseline",
        "status": "running",
        "model": args.model,
        "model_revision": model_rev,
        "dataset": DATASET,
        "dataset_revision": data_rev,
        "split": "test",
        "n_per_lang": args.n,
        "decoding": {"num_beams": 1, "do_sample": False, "task": "transcribe", "language": "forced"},
        "device": device,
        "dtype": str(dtype),
        "batch_size": args.batch_size,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "jiwer": getattr(jiwer, "__version__", "unknown"),
        },
        "normalizer": "NFC + lowercase + Unicode P*/S* -> space (keeps marks)",
        "started_at": datetime.now(UTC).isoformat(),
        "langs": {},
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    for code in args.langs:
        config, whisper_lang, script = LANGS[code]
        t0 = time.time()
        samples, parquet_path = load_samples(config, args.n, data_rev)
        digest = hashlib.sha256(Path(parquet_path).read_bytes()).hexdigest()[:16]
        load_s = time.time() - t0

        t0 = time.time()
        hyps: list[str] = []
        for i in range(0, len(samples), args.batch_size):
            batch = samples[i : i + args.batch_size]
            feats = processor([s["audio"] for s in batch], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.inference_mode():
                ids = model.generate(
                    feats.input_features.to(device, dtype),
                    language=whisper_lang,
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=440,
                )
            hyps += processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        infer_s = time.time() - t0
        audio_s = sum(len(s["audio"]) for s in samples) / SAMPLE_RATE

        refs_n = [normalize(s["ref"]) for s in samples]
        hyps_n = [normalize(h) for h in hyps]
        w = jiwer.process_words(refs_n, hyps_n)
        c = jiwer.process_characters(refs_n, hyps_n)
        ref_words = sum(len(r.split()) for r in refs_n)
        ref_chars = sum(len(r) for r in refs_n)

        with (out_dir / f"{code}.jsonl").open("w", encoding="utf-8") as f:
            for s, h, rn, hn in zip(samples, hyps, refs_n, hyps_n, strict=True):
                f.write(
                    json.dumps(
                        {
                            "lang": code,
                            "id": s["id"],
                            "path": s["path"],
                            "duration_s": round(len(s["audio"]) / SAMPLE_RATE, 3),
                            "ref": s["ref"],
                            "hyp_raw": h,
                            "ref_norm": rn,
                            "hyp_norm": hn,
                            "cer": round(jiwer.cer(rn, hn), 4) if rn else None,
                            "script_fraction": script_fraction(hn, script),
                            "max_repeat_run": max_repeat_run(hn),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        sf_vals = [v for v in (script_fraction(h, script) for h in hyps_n) if v is not None]
        run["langs"][code] = {
            "fleurs_config": config,
            "parquet_sha256_16": digest,
            "n": len(samples),
            "wer": round(w.wer, 4),
            "cer": round(c.cer, 4),
            "word_edits": {"S": w.substitutions, "D": w.deletions, "I": w.insertions, "ref_words": ref_words},
            "char_edits": {"S": c.substitutions, "D": c.deletions, "I": c.insertions, "ref_chars": ref_chars},
            "mean_script_fraction": round(float(np.mean(sf_vals)), 4) if sf_vals else None,
            "n_wrong_script_gt_20pct": sum(v < 0.8 for v in sf_vals),
            "n_repeat_run_ge_4": sum(max_repeat_run(h) >= 4 for h in hyps_n),
            "n_empty_hyp": sum(not h for h in hyps_n),
            "audio_s": round(audio_s, 1),
            "load_s": round(load_s, 1),
            "infer_s": round(infer_s, 1),
            "rtf": round(infer_s / audio_s, 4),
        }
        (out_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        summary = run["langs"][code]
        print(
            f"{code}: n={summary['n']} WER={summary['wer']:.1%} CER={summary['cer']:.1%} "
            f"script={summary['mean_script_fraction']} repeats={summary['n_repeat_run_ge_4']} "
            f"rtf={summary['rtf']}",
            flush=True,
        )

    run["status"] = "complete"
    run["finished_at"] = datetime.now(UTC).isoformat()
    (out_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
