# Audio Noise Robustness

How much does background noise hurt speech recognition and spoken-command understanding, and how much of that damage can low-cost adaptation recover?

This project measures **Whisper large-v3-turbo** on clean and noisy speech, then adapts it with **LoRA** and **DPO**, and compares the results on identical, seeded noise conditions.

> **Status: in progress.** Only what is listed under "Done" has been built and tested. Everything else is planned and has no results yet.

## Scope

| Language | Task | Data |
|---|---|---|
| English | Transcription + intent/slot extraction | [SLURP](https://github.com/pswietojanski/slurp) |
| Hindi, Marathi | Transcription | [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) |

- **Noise:** [ESC-50](https://github.com/karolpiczak/ESC-50) environmental sounds, mixed at clean, 15, 10, 5 and 0 dB SNR.
- **Hardware target:** a single 16 GB T4 GPU (Kaggle).

## Done

- **Language feasibility check.** Whisper large-v3-turbo was run on clean FLEURS speech in 11 Indian languages, and the languages to study were chosen from the results. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Deterministic noise mixing** ([`src/anr/mixing.py`](src/anr/mixing.py)). Noise is scaled to an exact SNR, using the speech's active-speech level so leading or trailing silence doesn't skew it. The noise segment is chosen by a seed, so the same utterance always gets the same noise. Mixes that would clip are turned down with one shared gain on speech and noise, which keeps the SNR intact. Silent inputs are rejected rather than mixed.
- **Tests** cover achieved SNR against target, repeatability, the clean control, clipping, silent or empty input, and noise clips shorter than the speech.
- **Frozen data manifests** ([`data/manifests/`](data/manifests)). Train/devel/test splits are disjoint by speaker, sentence and exact text. Noise is split by ESC-50 fold. The test grid is 4,256 utterances × 5 SNR tiers, and rebuilding it on a Mac and on Kaggle gives identical manifests.
- **Baseline** of Whisper large-v3-turbo on the full test grid. From clean to 0 dB SNR, English WER rises 11.8% → 31.8% and Marathi CER 24.6% → 48.9%, much of it invented, repeated text. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **LoRA training code** with exact resume, verified locally: an interrupted-and-resumed run reproduces an uninterrupted run's losses step for step.

## Planned

LoRA fine-tuning on mixed clean and noisy audio (GPU runs) → DPO alignment → chunked long-audio inference with latency and memory limits → SNR-vs-error plots and failure analysis.

## Run the tests

```bash
uv sync --all-extras
uv run pytest
```

## License notes

SLURP audio and ESC-50 are licensed for non-commercial use only, so any model trained on them inherits that restriction.
