# Audio Noise Robustness

This project measures how background noise affects Whisper large-v3-turbo in English, Hindi, and Marathi. It compares **Base**, **SFT** (supervised fine-tuning), and **DPO** (Direct Preference Optimization). A frozen text extractor measures English commands and abstention.

**SFT had the lowest transcription error in all three languages at 0 dB. DPO kept English intent accuracy near 78% and increased noise-only refusal from 19.2% to 95.6% relative to SFT.**

## Results

Each model transcribed **4,256 held-out utterances** at five noise levels, giving **21,280 cases per model**. The English refusal test also used **386 noise-only clips**. At 0 dB the mixer matched the levels of active speech and added background noise.

| Whisper checkpoint | English CER ↓ | Hindi CER ↓ | Marathi CER ↓ | English intent ↑ | English slot F1 ↑ | Noise-only refusal ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 21.0% | 22.8% | 48.2% | 67.7% | 54.1% | **97.7%** |
| SFT | **14.2%** | **16.7%** | **25.3%** | 78.0% | **58.7%** | 19.2% |
| DPO | 16.0% | 19.2% | 27.8% | **78.1%** | 58.6% | 95.6% |

Character error rate (CER), intent accuracy, and slot F1 in the table are measured at 0 dB. Noise-only refusal measures the English extractor's decision after transcription. Base still refused the most noise-only clips among the three models shown here. DPO retained the higher English intent accuracy of the adapted models.

<details>
<summary>Full results across the five noise levels</summary>

### Transcription

Cells show **CER / word error rate (WER)**. These are corpus-level rates. Insertions count as errors, so rates can exceed 100%.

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

### English commands

Cells show **intent accuracy / slot F1 / false refusal**. Each noise level has 1,856 speech examples. A false refusal occurs when the extractor abstains on an example with speech.

| Model | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 84.4% / 63.1% / 0.5% | 82.7% / 62.3% / 1.1% | 80.9% / 61.3% / 1.2% | 76.4% / 57.9% / 2.0% | 67.7% / 54.1% / 3.1% |
| SFT | 87.8% / 67.7% / 0.3% | 86.5% / 66.5% / 0.4% | 85.8% / 65.2% / 0.3% | 83.2% / 62.6% / 0.5% | 78.0% / 58.7% / 0.5% |
| DPO | 87.5% / 67.6% / 0.4% | 86.0% / 66.6% / 0.4% | 84.9% / 65.1% / 0.4% | 83.1% / 62.0% / 0.5% | 78.1% / 58.6% / 0.7% |

</details>

## Methodology

### Data and noise

- **SLURP** supplies 1,856 English test utterances and their intent and slot labels. **Kathbath** supplies 1,200 Hindi and 1,200 Marathi test utterances. The split checks cover speakers, sentence IDs, and utterance IDs. Development and test noise come from separate ESC-50 folds, with source recordings checked for overlap.
- Every utterance has a clean version and four noisy versions at **15, 10, 5, and 0 dB SNR**. Each noisy version reuses the same background recording and offset. The mixer measures active-speech RMS, scales the aligned noise to the target SNR, and applies a shared gain when needed to avoid clipping. Short background recordings wrap to the length of the speech.
- The final comparisons use Tesla T4 GPUs, the same frozen test grid, the same software and scoring rules, and greedy decoding with the language supplied by the manifest. The selected DPO checkpoint ran on a separate T4 worker with the same settings.

### Training and model selection

| Stage | Method |
| --- | --- |
| **Base** | Whisper large-v3-turbo at the revision pinned in the source. |
| **SFT** | LoRA on 12,000 training utterances, 70% with added noise and 30% clean. One epoch, 750 optimizer steps, and approximately 13.9 million trainable parameters. |
| **DPO** | Starts from SFT. Preferences reward correct transcripts over mistakes or silence on speech, and silence over invented words on noise-only clips. The selected run used 1,957 pairs, including 500 noise-only pairs, over 245 optimizer steps. |
| **English extractor** | A Qwen2.5-1.5B-Instruct LoRA adapter trained on 7,836 distinct English command transcripts and 1,173 abstention examples. Its weights and transcript normalization are fixed across the ASR comparisons. |

DPO checkpoint selection used 40 development utterances per language across the five noise levels and 394 development noise-only clips. The intended rule selected the lowest character error among checkpoints with at least 90% text-free output on noise. Every checkpoint missed the noise threshold, so the fallback selected the highest text-free rate and used character error to break ties. The held-out test followed selection.

### Scoring

CER and WER are edit counts divided by the total reference characters and words. English uses Whisper's text normalization. Hindi and Marathi preserve Unicode combining marks and normalize case, punctuation, and whitespace. English intent accuracy counts refusals on speech as errors. Slot F1 pools slot matches across examples after normalizing values. Noise-only refusal counts abstentions on clips with no speech.

## Experiments that changed the design

1. **Language feasibility.** A clean-speech FLEURS check used 100 utterances per language before adaptation. Hindi and Marathi baseline CER was 15.3% and 26.1% on that check. The multilingual noise benchmark then used separate Kathbath speech for these languages.
2. **Transcription and command reliability diverged.** SFT cut English CER at 0 dB from 21.0% to 14.2%. On pure noise it often produced command-like words such as “repeat” and “play,” and the extractor refused only 74 of 386 clips.
3. **An earlier preference-tuning experiment traded speech accuracy for refusal.** The English pipeline refused 384 of 386 noise-only clips (99.5%), while English CER at 0 dB rose to 24.8%. The selected DPO checkpoint brought that CER down to 16.0% and refused 369 of 386 noise-only clips (95.6%). That trade-off is why it represents DPO in the final lineup.
4. **The extractor initially learned a formatting shortcut.** It saw clean command transcripts with little punctuation and noise transcripts with punctuation. In a 400-command diagnostic, false refusals fell from 40.0% to 0.8% when the same transcripts were reformatted. We retrained after applying the same normalization to both transcript types and froze that extractor for the final tests. With reference transcripts, it reached 89.9% intent accuracy and 79.0% slot F1 in a separate control.
5. **DPO still transcribed background noise.** The selected checkpoint returned text-free output on only 3 of 394 development noise clips and 1 of 386 held-out noise clips. Its most common noise-only output was “oh.” The extractor rejected most of this filler, and 17 noise clips still produced an accepted extraction.

## Scope

The test grid uses short commands, read speech, and controlled mixtures. Severity is measured by SNR. These experiments do not establish how the pipeline behaves with overlapping speakers, music with lyrics, or long real-world recordings. Intent and slot results cover English only.

## Try it locally

Install the dependencies, run the checks, and transcribe a recording with the public Whisper base model. Set the spoken language to `en`, `hi`, or `mr`.

```sh
uv sync --all-extras
uv run pytest
uv run anr-transcribe recording.wav --lang en
```

The CLI processes longer files in overlapping windows and reports chunk timing and memory use. The project also checked the CLI on a 36.1-second composite recording, processing it in three windows. See [inference code](src/anr/inference.py) and the [smoke benchmark](scripts/benchmark_inference.py).

## Reproduce the experiments

| Component | Location |
| --- | --- |
| Frozen splits and noise mixing | [Data config](configs/data.yaml), [manifest builder](scripts/build_manifests.py), [mixer](src/anr/mixing.py) |
| SFT | [Training config](configs/train_asr.yaml), [trainer](scripts/train_asr.py) |
| DPO | [Training config](configs/train_dpo_v2.yaml), [pair builder](scripts/build_dpo_pairs.py), [trainer](scripts/train_dpo.py), [checkpoint selection](scripts/select_dpo_checkpoint.py) |
| English extractor | [Training config](configs/train_slu.yaml), [prompt and normalization](src/anr/slu.py) |
| Evaluation | [ASR](scripts/eval_asr.py), [English commands](scripts/eval_slu.py), [Kaggle runner](kaggle/eval_pipeline/eval_pipeline.py) |

With access to the private artifact repository, fetch the frozen manifests and packed audio and replay the baseline grid.

```sh
uv run hf auth login
uv run python scripts/fetch_data.py --audio
uv run python scripts/eval_asr.py \
  --grid data/manifests/grid_test.jsonl \
  --audio data/audio \
  --run-name base --batch-size 32
```

The [private Hugging Face artifact repository](https://huggingface.co/Parth0124/audio-noise-robustness-extraction) holds the adapters, source audio, and detailed run records. Generated files remain local under `artifacts/` and `data/`.
