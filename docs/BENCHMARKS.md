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

## 3. LoRA and DPO comparisons

*Pending.*
