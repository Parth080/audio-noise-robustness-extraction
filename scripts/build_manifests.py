"""Build the frozen data manifests from the raw corpora.

Prerequisite: `scripts/download_data.py esc50 slurp kathbath` has filled `raw_dir` from the
config (default artifacts/data/raw/). Kathbath is gated on Hugging Face, so that step needs
HF_TOKEN; this script itself makes no network calls. If you only want the frozen
manifests, download them with `scripts/fetch_data.py` instead of rebuilding.

Usage:
  python scripts/build_manifests.py --config configs/data.yaml

Writes to `out_dir` from the config (default data/manifests/):
  utterances.jsonl   one row per clean utterance (SLURP + Kathbath), with split and labels
  noise.jsonl        one row per ESC-50 clip, with split and ok/rejected status
  grid_devel.jsonl   devel utterances x SNR tiers (for tuning)
  grid_test.jsonl    test utterances x SNR tiers (held out until settings are frozen)
  build.json         counts, versions, source revisions and output digests

Ids, splits, noise choices, offsets and seeds depend only on the raw files, the seed and
the version constants; a few float fields can differ in the last digits across platforms.
`scripts/compare_manifests.py` checks two builds against each other with that tolerance.
With fewer Kathbath shards downloaded, the manifests are correspondingly smaller.
Next step (optional): `scripts/pack_audio.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from anr.audio import PREPROCESS_VERSION, SAMPLE_RATE, file_digest
from anr.data import esc50, kathbath, slurp
from anr.data.grid import build_grid, select_utterances
from anr.data.splits import assert_disjoint
from anr.data.store import load_many
from anr.metrics import NORM_VERSION
from anr.mixing import MIX_VERSION, SNR_GRID, SNR_GRID_VERSION

CORPORA = ("slurp", "kathbath", "esc50")


def write_jsonl(path: Path, rows: list[dict]) -> str:
    """Write rows with sorted keys (stable bytes across runs); returns the file's SHA-256."""
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_slurp_audio_stats(rows: list[dict], raw: Path) -> None:
    """Add duration, source sample rate and file digest to SLURP rows (in place)."""
    for r in rows:
        path = raw / r["audio_relpath"]
        info = sf.info(str(path))
        r["duration_s"] = round(info.frames / info.samplerate, 4)
        r["source_sample_rate"] = info.samplerate
        r["source_digest"] = file_digest(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config", default="configs/data.yaml", help="data config (seed, raw_dir, out_dir, grid caps)"
    )
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed, raw, out = cfg["seed"], Path(cfg["raw_dir"]), Path(cfg["out_dir"])
    missing = [name for name in CORPORA if not (raw / name / "SOURCE.json").exists()]
    if missing:
        raise SystemExit(
            f"raw corpora missing under {raw}: {', '.join(missing)}. "
            f"Run `python scripts/download_data.py {' '.join(missing)}` first."
        )
    out.mkdir(parents=True, exist_ok=True)

    print("SLURP ...", flush=True)
    s_rows, s_stats = slurp.assign_splits(slurp.load_rows(raw / "slurp"), seed)
    add_slurp_audio_stats(s_rows, raw / "slurp")
    for r in s_rows:
        r["audio_relpath"] = f"slurp/{r['audio_relpath']}"

    print("Kathbath ...", flush=True)
    k_rows, k_stats = kathbath.assign_splits(kathbath.load_rows(raw / "kathbath"), seed)
    for r in k_rows:
        r["audio_relpath"] = f"kathbath/{r['audio_relpath']}"

    utts = s_rows + k_rows
    for r in utts:
        r.update(preprocess_version=PREPROCESS_VERSION, sample_rate=SAMPLE_RATE, norm_version=NORM_VERSION)
    assert_disjoint(utts, ["speaker_id", "sentence_id", "utt_id"])

    print("ESC-50 ...", flush=True)
    noise = esc50.load_rows(raw / "esc50")
    for n in noise:
        n["audio_relpath"] = f"esc50/{n['audio_relpath']}"
    assert_disjoint([n for n in noise if n["status"] == "ok"], ["src_file"])

    noise_audio = {
        n["audio_relpath"]: esc50.load_noise(raw / n["audio_relpath"])[0]
        for n in noise
        if n["status"] == "ok"
    }
    digests, grids = {}, {}
    for split in ("devel", "test"):
        cap = cfg["grid"][f"{split}_per_speaker_cap"]
        chosen = select_utterances([u for u in utts if u["split"] == split], seed, cap)
        print(f"grid {split}: {len(chosen)} utterances x {len(SNR_GRID)} tiers, decoding ...", flush=True)
        speech = load_many(raw, [u["audio_relpath"] for u in chosen])
        grids[split] = build_grid(chosen, speech, noise, noise_audio, seed)
        digests[f"grid_{split}.jsonl"] = write_jsonl(out / f"grid_{split}.jsonl", grids[split])

    digests["utterances.jsonl"] = write_jsonl(out / "utterances.jsonl", utts)
    digests["noise.jsonl"] = write_jsonl(out / "noise.jsonl", noise)

    achieved = [
        abs(g["achieved_snr_db"] - g["target_snr_db"])
        for gs in grids.values()
        for g in gs
        if g["status"] == "ok" and g["target_snr_db"] is not None
    ]
    sources = {name: json.loads((raw / name / "SOURCE.json").read_text(encoding="utf-8")) for name in CORPORA}
    build = {
        "built_at": datetime.now(UTC).isoformat(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "config": cfg,
        "versions": {
            "preprocess": PREPROCESS_VERSION,
            "mix": MIX_VERSION,
            "snr_grid": SNR_GRID_VERSION,
            "snr_grid_values": SNR_GRID,
            "norm": NORM_VERSION,
            "slurp_split": slurp.SPLIT_VERSION,
            "kathbath_split": kathbath.SPLIT_VERSION,
            "noise": esc50.NOISE_VERSION,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        # Per-file Kathbath checksums stay in SOURCE.json; build.json keeps only the revision.
        "sources": {
            name: {k: v for k, v in info.items() if k != "files_sha256"} for name, info in sources.items()
        },
        "split_stats": {"slurp": s_stats, "kathbath": k_stats},
        "utterances_per_split": {
            f"{s}/{sp}": n for (s, sp), n in sorted(Counter((u["source"], u["split"]) for u in utts).items())
        },
        "noise_status": {
            f"{sp}/{st}": n
            for (sp, st), n in sorted(Counter((n["split"], n["status"]) for n in noise).items())
        },
        "grid": {
            split: {
                "rows": len(g),
                "rejected": sum(r["status"] != "ok" for r in g),
                "per_source": dict(Counter(r["source"] for r in g if r["snr_tier"] == "clean")),
                "noise_clips_used": len({r["noise_id"] for r in g if r["noise_id"]}),
            }
            for split, g in grids.items()
        },
        "max_abs_snr_error_db": max(achieved) if achieved else None,
        "outputs_sha256": digests,
    }
    (out / "build.json").write_text(json.dumps(build, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {k: build[k] for k in ("utterances_per_split", "noise_status", "grid", "max_abs_snr_error_db")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
