# Audio Noise Robustness

How much does background noise hurt Whisper, and can fine-tuning fix it without making the system act on noise?

This repository adapts **Whisper large-v3-turbo** to background noise in **English, Hindi and Marathi** with LoRA supervised fine-tuning (**SFT**), then applies Direct Preference Optimization (**DPO**) against invented text. English transcripts feed a small **intent/slot extractor** that is allowed to say "not sure". Everything is measured on a frozen grid of 4,256 held-out utterances at five noise levels (clean, 15, 10, 5 and 0 dB SNR) plus 386 clips of pure noise.

## Findings

- **SFT transcribes best.** At 0 dB SNR, character error rate (CER) falls from 21.0% to 14.2% in English, 22.8% to 16.7% in Hindi and 48.2% to 25.3% in Marathi. Every language and noise level improves, including clean audio.
- **SFT also made the system act on noise.** On pure noise, SFT Whisper produces command-like words ("repeat", "play"), so the extractor refuses only 19.2% of noise-only clips (base Whisper: 97.7%). Better transcription of speech made the pipeline more likely to act when nobody spoke.
- **DPO changes what Whisper invents, not whether it invents.** After DPO the pipeline refuses 95.6% of noise-only clips while keeping SFT's English intent accuracy (78.1% vs 78.0% at 0 dB). But DPO Whisper still outputs text on 385 of 386 noise clips: the inventions became filler ("oh") that the extractor rejects. DPO costs 1.8 to 2.5 CER points at 0 dB in each language.
- **Neither model learned to stay silent on noise.** The DPO training target (at least 90% empty output on development noise) was not met by any checkpoint; the best reached 3 of 394.

## Results

All numbers come from one matched comparison on Kaggle Tesla T4 GPUs: same test grid, decoding, software versions and frozen extractor. CER, intent accuracy and slot F1 are at 0 dB SNR.

| Whisper | English CER ↓ | Hindi CER ↓ | Marathi CER ↓ | English intent ↑ | English slot F1 ↑ | Noise-only refusal ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 21.0% | 22.8% | 48.2% | 67.7% | 54.1% | **97.7%** |
| SFT | **14.2%** | **16.7%** | **25.3%** | 78.0% | **58.7%** | 19.2% |
| DPO | 16.0% | 19.2% | 27.8% | **78.1%** | 58.6% | 95.6% |

<details>
<summary>All five noise levels</summary>

**Transcription:** CER / word error rate (WER). Corpus-level rates; insertions count as errors, so rates can exceed 100%.

| Language | Model | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | Base | 6.6% / 11.8% | 7.2% / 13.5% | 8.7% / 15.6% | 11.3% / 19.5% | 21.0% / 31.7% |
| English | SFT | 3.7% / 7.5% | 4.6% / 8.9% | 5.5% / 10.1% | 7.2% / 12.6% | 14.2% / 21.8% |
| English | DPO | 3.8% / 7.7% | 4.8% / 9.1% | 5.7% / 10.4% | 7.4% / 12.9% | 16.0% / 22.1% |
| Hindi | Base | 11.2% / 33.7% | 12.3% / 35.2% | 13.4% / 36.9% | 15.6% / 40.3% | 22.8% / 50.3% |
| Hindi | SFT | 9.5% / 28.3% | 9.9% / 29.6% | 10.8% / 31.0% | 12.6% / 34.2% | 16.7% / 40.0% |
| Hindi | DPO | 9.8% / 29.5% | 10.7% / 31.0% | 11.6% / 32.5% | 13.8% / 36.2% | 19.2% / 42.6% |
| Marathi | Base | 24.6% / 82.2% | 28.0% / 91.0% | 29.8% / 92.3% | 34.6% / 100.7% | 48.2% / 116.3% |
| Marathi | SFT | 14.0% / 55.4% | 16.1% / 58.4% | 17.0% / 60.8% | 19.5% / 65.1% | 25.3% / 72.0% |
| Marathi | DPO | 15.4% / 55.8% | 17.4% / 58.4% | 19.3% / 60.3% | 21.4% / 64.1% | 27.8% / 70.5% |

**English commands:** intent accuracy / slot F1 / false refusal (abstaining on real speech). 1,856 utterances per level.

| Model | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 84.4% / 63.1% / 0.5% | 82.7% / 62.3% / 1.1% | 80.9% / 61.3% / 1.2% | 76.4% / 57.9% / 2.0% | 67.7% / 54.1% / 3.1% |
| SFT | 87.8% / 67.7% / 0.3% | 86.5% / 66.5% / 0.4% | 85.8% / 65.2% / 0.3% | 83.2% / 62.6% / 0.5% | 78.0% / 58.7% / 0.5% |
| DPO | 87.5% / 67.6% / 0.4% | 86.0% / 66.6% / 0.4% | 84.9% / 65.1% / 0.4% | 83.1% / 62.0% / 0.5% | 78.1% / 58.6% / 0.7% |

</details>

Per-run predictions, metrics, plots and the full experiment reports (including failed attempts) are in the [Hugging Face artifact repository](https://huggingface.co/Parth0124/audio-noise-robustness-extraction). It is gated: request access on that page.

## Method

**Data.** SLURP supplies English voice-assistant commands with intent and slot labels (headset recordings). Kathbath supplies read Hindi and Marathi speech. Train, development and test splits are disjoint by speaker, sentence and exact text. Noise comes from ESC-50, split by fold so test noise recordings are never seen in training or model selection.

**Noise mixing** ([`src/anr/mixing.py`](src/anr/mixing.py)). Noise is scaled to an exact SNR relative to the speech's *active* level, so leading and trailing silence do not skew it. The noise segment is chosen from a seed derived from the utterance, so every run sees the identical mixture. Mixes that would clip get one shared gain on speech and noise, which keeps the SNR exact. The test grid is built once and frozen.

**Models.**

| Stage | What it does |
| --- | --- |
| Base | Whisper large-v3-turbo at a pinned revision, greedy decoding, language given. |
| SFT | LoRA (r=16, 13.9M trainable parameters) on 12,000 training clips, 70% mixed with noise at 0 to 15 dB. One epoch on a T4 with fp16 frozen weights and gradient checkpointing. |
| DPO | Starts from SFT with SFT as the frozen reference. Preference pairs favour the correct transcript over Whisper's own mistakes, speech over silence on real speech, and silence over invented words on noise-only clips. 1,957 pairs, 245 steps; checkpoint chosen on development data only. |
| Extractor | Qwen2.5-1.5B-Instruct with LoRA, trained on gold SLURP transcripts plus "abstain" examples from noise-only transcripts. Outputs JSON: intent, slots, abstain. Frozen for every comparison. |

**Scoring** ([`src/anr/metrics.py`](src/anr/metrics.py)). Corpus CER and WER from edit counts. English uses Whisper's English text normalizer, so "five am" and "5 am" match. Hindi and Marathi keep Unicode combining marks and normalise case, punctuation and whitespace. Intent accuracy counts a refusal on speech as wrong. Slot F1 is micro-averaged over (type, value) pairs after the same normalisation.

**What changed the design.** The first extractor learned to refuse based on punctuation rather than content (40% false refusals on punctuated commands), so transcripts are now normalised before the extractor sees them. The first DPO run (two epochs, more noise pairs) reached 99.5% noise refusal but raised English CER at 0 dB to 24.8% through repetition loops, so it was replaced by a shorter run with checkpoint selection on development data.

## Repository layout

```
src/anr/            library: audio loading, noise mixing, metrics, Whisper and extractor wrappers, long-audio CLI
src/anr/data/       corpus loaders, speaker-disjoint splits, frozen evaluation grid, packed-audio store
scripts/            command-line entry points: data, training, evaluation, plots
configs/            data and training configurations (every run records the config hash it used)
kaggle/             thin runners that execute the scripts on Kaggle T4 GPUs with checkpoint sync to Hugging Face
tests/              unit tests (no GPU or network needed)
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --all-extras
uv run pytest
```

Transcribe a recording with base Whisper large-v3-turbo (downloads the public model on first use; runs on CUDA, Apple MPS or CPU):

```sh
uv run anr-transcribe recording.wav --lang en      # en, hi or mr
```

Long files are processed in overlapping windows; the CLI reports per-chunk latency and peak memory. With access to the artifact repository you can add the trained adapters:

```sh
hf download Parth0124/audio-noise-robustness-extraction \
  --include "adapters/dpo-v2-whisper-20261221T135305Z/adapter/*" \
  --include "adapters/slu-qwen15-v2-20261220T213649Z/adapter/*" \
  --local-dir artifacts/hf
uv run anr-transcribe recording.wav --lang en \
  --adapter artifacts/hf/adapters/dpo-v2-whisper-20261221T135305Z/adapter \
  --extractor artifacts/hf/adapters/slu-qwen15-v2-20261220T213649Z/adapter
```

The SFT adapter is `adapters/lora-mix-20261220T153615Z/adapter` in the same repository.

## Reproduce the experiments

**1. Data.** Either fetch the frozen manifests and packed audio (needs access to the artifact repository and `HF_TOKEN` set):

```sh
uv run python scripts/fetch_data.py --audio
```

or rebuild them from the public sources. ESC-50 and SLURP download directly. Kathbath is gated on Hugging Face: accept its terms and set `HF_TOKEN`. Plan for about 15 GB of downloads and packed audio (keep about 30 GB free while archives are extracted).

```sh
uv run python scripts/download_data.py esc50 slurp kathbath --kathbath-train-shards 4
uv run python scripts/build_manifests.py --config configs/data.yaml
uv run python scripts/pack_audio.py --out .   # writes data/audio, like fetch_data.py
```

**2. Train and evaluate.** Each script documents its inputs in `--help`.

| Step | Entry point | Config |
| --- | --- | --- |
| Evaluate Whisper on the SNR grid | [`scripts/eval_asr.py`](scripts/eval_asr.py) | |
| SFT | [`scripts/train_asr.py`](scripts/train_asr.py) | [`configs/train_asr.yaml`](configs/train_asr.yaml) |
| Extractor | [`scripts/build_slu_data.py`](scripts/build_slu_data.py), [`scripts/train_slu.py`](scripts/train_slu.py) | [`configs/train_slu.yaml`](configs/train_slu.yaml) |
| DPO | [`scripts/make_dpo_candidates.py`](scripts/make_dpo_candidates.py), [`scripts/build_dpo_pairs.py`](scripts/build_dpo_pairs.py), [`scripts/train_dpo.py`](scripts/train_dpo.py), [`scripts/select_dpo_checkpoint.py`](scripts/select_dpo_checkpoint.py) | [`configs/train_dpo_v2.yaml`](configs/train_dpo_v2.yaml) |
| Evaluate the extractor | [`scripts/transcribe_noise.py`](scripts/transcribe_noise.py), [`scripts/eval_slu.py`](scripts/eval_slu.py) | |
| Plots and summaries | [`scripts/plot_results.py`](scripts/plot_results.py), [`scripts/summarize_runs.py`](scripts/summarize_runs.py) | |

For example, the base-model evaluation:

```sh
uv run python scripts/eval_asr.py --grid data/manifests/grid_test.jsonl --audio data/audio --run-name base
```

Training fits a single 16 GB T4. Every run writes a `run.json` recording its command, config or input hashes, code commit and software versions, and the trainers resume exactly after interruption: a resumed run reproduces an uninterrupted run's losses step for step. The [`kaggle/`](kaggle) runners are how the reported runs were executed. They need your own Kaggle account and a private Kaggle dataset holding a Hugging Face token; see [`kaggle/common.py`](kaggle/common.py).

Comparisons are only valid on one device type: the same model gives slightly different greedy transcripts on Apple MPS and on a T4, so every number above comes from T4 runs.

## Scope and limitations

- Short commands (SLURP) and read speech (Kathbath) with controlled, synthetic mixtures. No overlapping speakers, music with lyrics or long real-world recordings.
- Intent and slot extraction is English only; there is no labelled Hindi or Marathi command data.
- "Noise-only" is one definition of insufficient evidence. Heavily masked speech is not labelled as unintelligible.
- One training run per configuration; no variance across seeds.
- The extractor decodes without sampling, but the pinned Qwen2.5 revision's `generation_config.json` adds a repetition penalty of 1.1. It is identical in every comparison, but it slightly discourages copying transcript words into slot values, so absolute slot F1 may be understated.

## License

Code: [MIT](LICENSE). The trained adapters are released for non-commercial use only (CC BY-NC 4.0), because SLURP audio and ESC-50 are licensed for non-commercial use. Datasets and base models keep their own terms: [SLURP](https://github.com/pswietojanski/slurp), [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath), [ESC-50](https://github.com/karolpiczak/ESC-50), [Whisper](https://github.com/openai/whisper/blob/main/LICENSE), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
