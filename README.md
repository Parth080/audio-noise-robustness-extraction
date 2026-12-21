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
- **Hardware target:** a single 16 GB T4 GPU (Kaggle) for training; evaluation runs on one fixed device so checkpoints are comparable.

## Done

- **Language feasibility check.** Whisper large-v3-turbo was run on clean FLEURS speech in 11 Indian languages, and the languages to study were chosen from the results. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Deterministic noise mixing** ([`src/anr/mixing.py`](src/anr/mixing.py)). Noise is scaled to an exact SNR, using the speech's active-speech level so leading or trailing silence doesn't skew it. The noise segment is chosen by a seed, so the same utterance always gets the same noise. Mixes that would clip are turned down with one shared gain on speech and noise, which keeps the SNR intact. Silent inputs are rejected rather than mixed.
- **Tests** cover achieved SNR against target, repeatability, the clean control, clipping, silent or empty input, and noise clips shorter than the speech.
- **Frozen data manifests** (`data/manifests/` in the [Hugging Face repo](https://huggingface.co/Parth0124/audio-noise-robustness-extraction)). Train/devel/test splits are disjoint by speaker, sentence and exact text. Noise is split by ESC-50 fold. The test grid is 4,256 utterances × 5 SNR tiers, and rebuilding it on a Mac and on Kaggle gives identical manifests.
- **Baseline** of Whisper large-v3-turbo on the full test grid. From clean to 0 dB SNR, English WER rises 11.8% → 31.8% and Marathi CER 24.6% → 48.9%, much of it invented, repeated text. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **LoRA training code** with exact resume, verified locally: an interrupted-and-resumed run reproduces an uninterrupted run's losses step for step. On Kaggle, a run stopped in one session resumes in a new session from a checkpoint synced to the Hugging Face Hub.
- **LoRA adaptation** (12,000 clips, 70% noisy, one epoch on a T4) improves every language and noise level with no clean-audio regression. Character error rate at 0 dB SNR: English 21.0% → 14.2%, Hindi 22.3% → 16.8%, Marathi 48.9% → 25.4%. Repetition loops across the test grid fall from 83 to 6. English gains are mostly domain adaptation; Hindi gains grow with noise. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md).

- **Intent/slot extraction** with a fine-tuned Qwen2.5-1.5B-Instruct (LoRA). With perfect transcripts: 89.9% intent accuracy, 79.0% slot F1. Through the LoRA Whisper's transcripts, intent accuracy at 0 dB SNR rises from 67.5% to 78.2%. But on noise with no speech, that pipeline refuses only 19.2% of the time (97.7% with the baseline Whisper), because the adapted Whisper invents command-like text. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Planned

DPO alignment against invented text (especially command-like output on noise) → chunked long-audio inference with latency and memory limits → SNR-vs-error plots and failure analysis.

## Where things live

GitHub holds the code, configs, tests and docs. Data files (manifests, noise-only transcripts, DPO preference pairs), packed audio, model adapters and run results live in the [Hugging Face repo](https://huggingface.co/Parth0124/audio-noise-robustness-extraction). After cloning:

```bash
uv sync --all-extras
HF_TOKEN=... uv run python scripts/fetch_data.py           # data/manifests, data/slu, data/dpo
HF_TOKEN=... uv run python scripts/fetch_data.py --audio   # plus packed audio (large)
```

## Run the tests

```bash
uv sync --all-extras
uv run pytest
```

## License notes

SLURP audio and ESC-50 are licensed for non-commercial use only, so any model trained on them inherits that restriction.
