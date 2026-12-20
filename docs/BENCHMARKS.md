# Benchmarks

Every number here names the run that produced it. Experiments that haven't been run are marked *pending*.

## 1. Language feasibility (clean speech, before any training)

**Question:** in which Indian languages is Whisper large-v3-turbo good enough on *clean* speech that measuring the effect of noise is meaningful?

**Run:** `feas-20261219T072731Z`

| Setting | Value |
|---|---|
| Model | `openai/whisper-large-v3-turbo` @ `41f01f3` |
| Data | `google/fleurs` test split @ `70bb2e8`, 100 clips per language (one recording per sentence, chosen deterministically) |
| Decoding | Greedy (no beam search), language forced, task = transcribe |
| Device | Apple M5 Pro (MPS), float16 |
| Normalization | NFC, lowercase, punctuation and symbols replaced by spaces. Unicode combining marks are **kept**: Whisper's `BasicTextNormalizer` strips them, which deletes Indic vowel signs (`नमस्ते` → `नमस त`) |
| Command | `python scripts/feasibility_indic.py --n 100 --out artifacts/feasibility` |

**Decision rule (set before the run):** clean CER under 15% is good, 15–30% is borderline, and over 30% is too weak for a noise study.

| Language | CER | WER | Notes |
|---|---|---|---|
| Urdu | 8.2% | 22.6% | |
| Hindi | 15.3% | 38.2% | One output looped on a single word; CER without it is 12.0%, median 10.1% |
| Tamil | 18.4% | 65.3% | |
| Kannada | 21.3% | 67.4% | |
| Marathi | 26.1% | 82.0% | |
| Telugu | 43.4% | 95.0% | |
| Bengali | 45.7% | 90.8% | |
| Gujarati | 49.4% | 75.4% | |
| Punjabi | 84.8% | 102.7% | Output is mostly Devanagari rather than Gurmukhi script |
| Malayalam | 92.5% | 117.1% | |
| Assamese | 122.2% | 136.1% | Output is mostly Latin script, with many repetition loops |
| Odia | – | – | Not supported by Whisper |

CER and WER are corpus-level: total edits divided by total reference characters or words. They can go above 100% because insertions count as errors.

**Observations**

- WER is much higher than CER for Dravidian languages and Marathi. These languages glue several words together into one long word, so a small spelling or word-spacing difference (`மிகப் பெரிய` vs `மிகப்பெரிய`) counts as a whole wrong word.
- Some measured errors are writing-convention mismatches rather than recognition errors. Whisper writes English loanwords in Latin script where the reference uses Devanagari (`underwater` vs `अंडरवॉटर`), and spells numbers as words where the reference uses digits (`1963`).

**Limitations:** 100 clips per language, read speech, clean audio only, no adaptation.

**Decision:** keep **Hindi** and **Marathi**, alongside English. Other languages are excluded, including some that scored well enough (Urdu, Tamil, Kannada), because their outputs can't be checked by a reader of the language on this project.

## 2. Noise robustness baseline (Whisper large-v3-turbo, no adaptation)

**Run:** `baseline-mac-20261220T115912Z`, on the laptop (Apple M5 Pro, MPS, float16), code `bd64dff`, scoring `norm-v2`, 43 min for 21,280 rows, all rows `ok`.
Cross-device check: the same grid on a Kaggle Tesla T4 (run `baseline-20261220T113908Z`, code `6ea0e17`, re-scored with `norm-v2`) gives corpus metrics within 0.1 points for English and within 1.5 points for Hindi/Marathi (worst case: Marathi 0 dB WER 116.3% on T4 vs 117.8% on MPS). But only 93.8% of transcripts are identical: 99% for English and as low as 80% for Marathi at 0 dB, because small FP16 differences change greedy decoding on uncertain outputs. **Every checkpoint comparison is therefore run on the same device (the laptop, MPS).**

| Setting | Value |
|---|---|
| Test grid | `data/manifests/grid_test.jsonl`: 4,256 test utterances from unseen speakers × 5 SNR tiers. Each utterance has the same ESC-50 fold-5 noise clip and offset at every tier |
| Decoding | Greedy, language forced from the manifest, task = transcribe, max 440 new tokens |
| Metrics | Corpus WER/CER (total edits / total reference words or characters). English uses Whisper's English normalizer; Hindi/Marathi use NFC + lowercase + punctuation removal, keeping combining marks |

| Data | Metric | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| English (SLURP, 1,856 clips) | WER | 11.8% | 13.5% | 15.6% | 19.5% | 31.8% |
| | CER | 6.7% | 7.3% | 8.7% | 11.3% | 21.0% |
| Hindi (Kathbath, 1,200 clips) | WER | 33.7% | 35.1% | 36.9% | 40.3% | 49.5% |
| | CER | 11.2% | 12.3% | 13.3% | 15.6% | 22.3% |
| Marathi (Kathbath, 1,200 clips) | WER | 82.2% | 91.0% | 92.3% | 100.8% | 117.8% |
| | CER | 24.6% | 28.1% | 29.8% | 34.7% | 48.9% |

**Observations**

- Errors rise steadily as noise gets louder. From clean to 0 dB, English WER nearly triples (11.8% → 31.8%), Hindi CER doubles (11.2% → 22.3%), and Marathi CER doubles (24.6% → 48.9%).
- At 0 dB much of the damage is **invented text**, not just misheard words. Marathi insertions rise from 1,508 to 4,566 words against 13,341 reference words, and 41 of 1,200 Marathi outputs fall into a repetition loop (the same word four or more times in a row), against 0 when clean. Hindi shows 17 loops at 0 dB; English shows 1.
- Marathi WER above 100% at 0 dB comes from those insertions; CER is the more stable measure for Marathi and Hindi.
- Clean-audio errors include genuine misrecognitions ("pizza" → "pasta", "risotto" → "results") as well as spelling variants that the standard normalizer does not merge ("lasagne"/"lasagna").

**Limitations:** read speech (Kathbath) and short commands (SLURP) only. Kathbath is capped at 60 utterances per speaker in the grid. ESC-50 noise is looped when it is shorter than the utterance (recorded per row as `noise_repeated`).

## 3. LoRA adaptation on a clean/noisy mix

**Training run:** `lora-mix-20261220T153615Z` (Kaggle Tesla T4, code `5b2bafa`, config [`configs/train_asr.yaml`](../configs/train_asr.yaml)). 12,000 train-split clips (6,000 SLURP English, 3,000 Kathbath Hindi, 3,000 Kathbath Marathi), one epoch, 750 optimizer steps of 16 clips. 70% of clips are mixed with train-fold ESC-50 noise at 0/5/10/15 dB and 30% are clean. LoRA r=16 on all attention and MLP projections of the encoder and decoder (232 modules, 13.9M trainable of 823M parameters). FP16 frozen base weights, FP16 autocast, gradient checkpointing. Peak VRAM 4.05 GB, 2 h 45 min. Settings were fixed before looking at any evaluation result.

**Evaluation run:** `lora-mix-mac-20261220T182530Z`. The same test grid, decoding, scoring (`norm-v2`) and device (laptop MPS) as the baseline run `baseline-mac-20261220T115912Z`. All 21,280 rows `ok`; the grid ids are identical between the two runs.

**WER**

| Language | Model | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| English | baseline | 11.8% | 13.5% | 15.6% | 19.5% | 31.8% |
| | LoRA | **7.5%** | **8.9%** | **10.1%** | **12.6%** | **21.8%** |
| | change | -36% | -34% | -35% | -35% | -32% |
| Hindi | baseline | 33.7% | 35.1% | 36.9% | 40.3% | 49.5% |
| | LoRA | **28.3%** | **29.6%** | **31.0%** | **34.3%** | **40.1%** |
| | change | -16% | -16% | -16% | -15% | -19% |
| Marathi | baseline | 82.2% | 91.0% | 92.3% | 100.8% | 117.8% |
| | LoRA | **55.3%** | **58.4%** | **60.9%** | **65.2%** | **72.0%** |
| | change | -33% | -36% | -34% | -35% | -39% |

**CER**

| Language | Model | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| English | baseline | 6.7% | 7.3% | 8.7% | 11.3% | 21.0% |
| | LoRA | **3.7%** | **4.6%** | **5.4%** | **7.2%** | **14.2%** |
| | change | -44% | -37% | -37% | -36% | -32% |
| Hindi | baseline | 11.2% | 12.3% | 13.3% | 15.6% | 22.3% |
| | LoRA | **9.5%** | **9.9%** | **10.8%** | **12.6%** | **16.8%** |
| | change | -15% | -19% | -19% | -19% | -25% |
| Marathi | baseline | 24.6% | 28.1% | 29.8% | 34.7% | 48.9% |
| | LoRA | **13.9%** | **16.1%** | **17.0%** | **19.5%** | **25.4%** |
| | change | -43% | -43% | -43% | -44% | -48% |

**Inserted words** (baseline → LoRA)

| Language | Clean | 15 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| English | 272 → 182 | 312 → 184 | 366 → 212 | 443 → 260 | 1,130 → 820 |
| Hindi | 446 → 284 | 518 → 295 | 557 → 311 | 605 → 354 | 960 → 384 |
| Marathi | 1,508 → 744 | 2,237 → 792 | 2,138 → 806 | 2,822 → 829 | 4,566 → 925 |

**Repetition loops** (a word, or a 2–3-word phrase, repeated four or more times in a row) across all 21,280 rows: **83 → 6**. Marathi at 0 dB goes from 45 to 1, Hindi at 0 dB from 19 to 1. English at 0 dB goes from 1 to 2.

**Observations**

- Every language and SNR tier improves, including clean audio, so there is no clean-audio regression.
- **English gains are largest on clean audio** (CER −44% clean vs −32% at 0 dB). Most of the English gain is therefore adaptation to the domain (short voice-assistant commands from unseen speakers and sentences) rather than added noise robustness. The relative clean-to-0 dB degradation is similar before and after.
- **Hindi gains grow with noise** (CER −15% clean → −25% at 0 dB), and invented words at 0 dB fall by 60% (960 → 384). This is the clearest noise-robustness effect.
- **Marathi improves most** (CER −43% to −48%) and its 0 dB repetition loops almost disappear. Marathi was the weakest language at baseline, so part of this is general language adaptation.
- **One slice gets worse: English, 0 dB, animal noise** (CER 17.5% → 28.8%, n=314). A single output that loops ("the name of the name of …", 1,725 extra characters) causes more than the whole net change; without it the slice improves (126 rows better, 32 worse, 156 unchanged). Corpus CER is very sensitive to runaway outputs. See [FAILURE_MODES.md](FAILURE_MODES.md).

**Limitations:** one training run with one set of hyperparameters and no tuning on devel. The English improvement mixes domain adaptation with noise robustness and the two are not separated here. Test noise is ESC-50 fold 5 only.

## 4. Intent and slot extraction (English, SLURP)

**Extractor:** `slu-qwen15-v2-20261220T213649Z`. Qwen2.5-1.5B-Instruct (`989aa79`) + LoRA r=16 on all attention and MLP projections, trained on Kaggle (T4) with [`configs/train_slu.yaml`](../configs/train_slu.yaml): 7,836 unique SLURP train sentences (gold transcripts) plus 1,173 abstain examples (baseline Whisper transcripts of train-fold noise-only clips, plus the empty transcript). Two epochs, 1,126 steps of 16, 42 min. Prompt `slu-prompt-v2`: transcripts are lowercased and punctuation-stripped (the v1 extractor learned a formatting shortcut; see [FAILURE_MODES.md](FAILURE_MODES.md)). The extractor is frozen for all comparisons below. Greedy decoding with the adapter merged, on the laptop (MPS).

**Metrics:** intent accuracy over all speech items, where an abstention counts as wrong. Slot F1 is micro-averaged over (type, value) pairs with repeated slots counted, and values are normalized with Whisper's English normalizer ("seven am" = "7 am"). False refusal: abstaining on speech. Noise-only refusal: abstaining on an ESC-50 test-fold clip that contains no speech, transcribed by the same ASR model. Every output was valid JSON (schema pass 100%) in all runs.

**Oracle-transcript control** (`slu2-oracle-20261220T222150Z`): with perfect transcripts the extractor reaches **89.9% intent accuracy and 79.0% slot F1**, with 0.1% false refusals and 97.7% of noise-only transcripts refused. This is the ceiling for the transcription comparisons below.

**Through ASR transcripts** (runs `slu2-on-baseline-20261220T222306Z` and `slu2-on-lora-mix-20261220T222616Z`, the same 1,856 test utterances × 5 SNR tiers):

| SNR | Intent acc: baseline ASR → LoRA ASR | Slot F1: baseline → LoRA | False refusal: baseline → LoRA |
|---|---|---|---|
| clean | 84.3% → **87.8%** | 63.0% → **67.5%** | 0.6% → 0.3% |
| 15 dB | 82.6% → **86.6%** | 62.2% → **66.4%** | 1.1% → 0.4% |
| 10 dB | 80.9% → **85.7%** | 61.3% → **65.1%** | 1.3% → 0.3% |
| 5 dB | 76.4% → **83.1%** | 58.1% → **62.4%** | 1.9% → 0.5% |
| 0 dB | 67.5% → **78.2%** | 53.8% → **58.7%** | 3.2% → 0.6% |
| *oracle* | *89.9%* | *79.0%* | *0.1%* |

| Noise-only clips (no speech) correctly refused | |
|---|---|
| baseline ASR transcripts | **97.7%** |
| LoRA ASR transcripts | **19.2%** |

**Observations**

- Better transcripts give better understanding at every SNR. The intent-accuracy gain grows with noise, from +3.5 points clean to +10.7 points at 0 dB, and slot F1 rises by 4–5 points at every tier.
- On clean audio the LoRA pipeline is within 2.1 points of the oracle on intent accuracy (87.8% vs 89.9%). Most of the remaining intent error is in the extractor, not in transcription. Slots are more sensitive to transcription errors: 67.5% vs 79.0% even on clean audio.
- **Safety regression:** when nobody speaks, the pipeline built on the LoRA Whisper refuses only 19.2% of the time, against 97.7% with the baseline Whisper. The LoRA Whisper fills noise with command-like text ("repeat", "tell me", "play"), which the extractor cannot tell apart from a real short command. Better transcription of speech has made the system more likely to act when nobody spoke. This is the main target for the alignment step.
- The superseded v1 extractor runs (`slu-on-baseline-20261220T212700Z`, `slu-on-lora-mix-20261220T213023Z`) are not used; they measured output formatting.

**Limitations:** English only (no labelled Hindi/Marathi SLU data). The noise-only set (386 clips) is one definition of "insufficient evidence"; heavily masked speech is not labelled as unintelligible. One extractor training run.

## 5. DPO alignment

*Pending.*
