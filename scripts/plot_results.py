"""Render the SNR benchmark plots from saved ASR and extractor metrics.

Usage:
  python scripts/plot_results.py --out figures \\
      --condition Original runs/<asr run>/metrics.csv runs/<slu run>/metrics.json \\
      --condition LoRA runs/<asr run>/metrics.csv runs/<slu run>/metrics.json

Writes transcription-vs-snr.{png,svg} (CER and WER per language and SNR tier) and
english-command-outcomes.{png,svg} (intent accuracy and slot F1 per tier, and the noise-only refusal rate)
into --out. Each --condition is one line or bar; colours repeat after four conditions.
Needs matplotlib (the `analysis` extra).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--condition",
        action="append",
        nargs=3,
        required=True,
        metavar=("LABEL", "ASR_METRICS_CSV", "EXTRACTOR_METRICS_JSON"),
        help="one model: legend label, eval_asr.py metrics.csv, eval_slu.py metrics.json (repeatable)",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory for the figures")
    args = parser.parse_args()

    import matplotlib  # imported here so --help works without the analysis extra

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    tiers = ("clean", "15", "10", "5", "0")
    labels = ("Clean", "15", "10", "5", "0")
    colors = ("#4b5563", "#0369a1", "#7e22ce", "#047857")
    langs = {"en": "English", "hi": "Hindi", "mr": "Marathi"}
    fig, asr_axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, layout="constrained")
    slu_fig, slu_axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    for i, (condition, asr_path, slu_path) in enumerate(args.condition):
        color = colors[i % len(colors)]
        with Path(asr_path).open(encoding="utf-8", newline="") as stream:
            rows = {
                (row["lang"], row["snr_tier"]): row
                for row in csv.DictReader(stream)
                if row["slice"] == "tier"
            }
        for col, (lang, name) in enumerate(langs.items()):
            for r, metric in enumerate(("cer", "wer")):
                ax = asr_axes[r, col]
                ax.plot(
                    labels,
                    [float(rows[lang, tier][metric]) for tier in tiers],
                    color=color,
                    marker="o",
                    markersize=4,
                    label=condition,
                )
                if col == 0:
                    ax.set_ylabel({"cer": "Character error rate", "wer": "Word error rate"}[metric])
                if r == 0:
                    ax.set_title(name)
                ax.set_xlabel("SNR (dB)" if r else "")
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
                ax.grid(axis="y", alpha=0.25)

        slices = json.loads(Path(slu_path).read_text(encoding="utf-8"))["slices"]
        for ax, metric, title in zip(
            slu_axes[:2], ("intent_accuracy", "slot_f1"), ("Intent accuracy", "Slot F1"), strict=True
        ):
            ax.plot(
                labels,
                [slices[f"tier={tier}"][metric] for tier in tiers],
                color=color,
                marker="o",
                markersize=4,
                label=condition,
            )
            ax.set(title=title, xlabel="SNR (dB)")
            ax.grid(axis="y", alpha=0.25)
        noise = slices["kind=noise_only"]
        bar = slu_axes[2].bar(i, noise["abstention_rate_unintelligible"], color=color)
        slu_axes[2].bar_label(
            bar,
            labels=[f"{noise['abstain_on_unintelligible']}/{noise['n_unintelligible']}"],
            padding=3,
            fontsize=8,
        )

    for ax in slu_axes:
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    slu_axes[2].set(title="Noise-only refusal")
    slu_axes[2].set_xticks(
        range(len(args.condition)), [c[0] for c in args.condition], rotation=25, ha="right"
    )
    fig.suptitle("Speech recognition under background noise")
    slu_fig.suptitle("English command understanding")
    asr_axes[0, 1].legend(fontsize=8, loc="upper left")
    slu_axes[0].legend(fontsize=8, loc="lower left")
    args.out.mkdir(parents=True, exist_ok=True)
    for chart, name in ((fig, "transcription-vs-snr"), (slu_fig, "english-command-outcomes")):
        chart.savefig(args.out / f"{name}.png", dpi=180, facecolor="white")
        chart.savefig(args.out / f"{name}.svg", facecolor="white")


if __name__ == "__main__":
    main()
