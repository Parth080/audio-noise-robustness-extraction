# Audio Noise Robustness

Benchmarking Whisper large-v3-turbo on noisy speech in English, Hindi, and Marathi. The project compares the base model, LoRA adaptation, and two rounds of Direct Preference Optimization (DPO). A frozen text extractor scores English commands and decides when to abstain.

**LoRA delivered the lowest transcription error across all three languages at 0 dB. DPO v2 kept English intent accuracy near 78% while raising noise-only refusal from 19.2% to 95.6%.**

## Results

The Kaggle Tesla T4 comparison replayed the same **4,256 held-out utterances** at five levels of background noise, for **21,280 transcription cases per model**. The English refusal test used **386 separate noise-only recordings**. At 0 dB, the mixer matched active-speech and background-noise levels.

| Whisper checkpoint | English CER ↓ | Hindi CER ↓ | Marathi CER ↓ | English intent ↑ | English slot F1 ↑ | Noise-only refusal ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 21.0% | 22.8% | 48.2% | 67.7% | 54.1% | 97.7% |
| LoRA | **14.2%** | **16.7%** | **25.3%** | 78.0% | **58.7%** | 19.2% |
| DPO v1 | 24.8% | 19.8% | 27.2% | 77.3% | 56.8% | **99.5%** |
| DPO v2 | 16.0% | 19.2% | 27.8% | **78.1%** | 58.6% | 95.6% |

Character error rate (CER), intent accuracy, and slot F1 in the table are measured at 0 dB. Noise-only refusal measures the **English command pipeline**, after transcription. DPO v2 produced text on 385 of 386 noise-only clips, usually short filler such as “oh.” The extractor refused 369 of those 386 clips. Results come from short corpus recordings and controlled environmental noise mixtures.

## Experiment design

1. **Build the test grid.** English speech and command labels come from SLURP, Hindi and Marathi speech from Kathbath, and background sounds from ESC-50. The tests use clean audio and 15, 10, 5, and 0 dB mixes with fixed noise selections and offsets.
2. **Adapt Whisper.** The supervised LoRA run used 12,000 training clips. DPO v1 and v2 both start from that same LoRA checkpoint. Their preferences compare transcript corrections and responses to noise-only audio.
3. **Score speech and commands.** Evaluate each checkpoint with the same test grid, decoding settings, and scoring code on T4 hardware. The frozen English extractor scores the intent, slots, and abstention behavior downstream.

| Component | Location |
| --- | --- |
| Audio mixing, inference, scoring, and checkpoints | `src/anr/` |
| Training, data preparation, and evaluation entry points | `scripts/` |
| Training and validation settings | `configs/` |
| Notebook runners | `kaggle/` |
| Local microphone and comparison interface | `dashboard/` |
| Automated checks | `tests/` |

## Try it locally

Install the dependencies and transcribe a recording with the public Whisper base model. The CLI supports English (`en`), Hindi (`hi`), and Marathi (`mr`).

```sh
uv sync --all-extras
uv run anr-transcribe recording.wav --lang en
uv run pytest
```

The CLI processes longer audio in overlapping windows and reports chunk timing and memory use. To compare the trained checkpoints side by side, authenticate to the private Hugging Face artifact repository and launch the dashboard.

```sh
uv run hf auth login
uv run python scripts/demo_dashboard.py --fetch --port 0
```

Open the local address printed in the terminal. Record or upload a clip of up to 30 seconds and select the spoken language. The dashboard shows transcriptions for the four benchmark conditions and the early LoRA smoke checkpoint. Audio is processed on your machine.

## Reproduce the experiments

```sh
uv run python scripts/fetch_data.py --audio
uv run python scripts/train_asr.py --help
uv run python scripts/train_dpo.py --help
uv run python scripts/eval_asr.py --help
uv run python scripts/eval_slu.py --help
```

The [private Hugging Face artifact repository](https://huggingface.co/Parth0124/audio-noise-robustness-extraction) contains the experiment inputs, adapters, per-run measurements, and detailed reports. Run `uv run python scripts/build_dashboard_examples.py` with the packed audio and run metadata available to enable the optional listening clips. Generated artifacts are stored locally under `artifacts/`.
