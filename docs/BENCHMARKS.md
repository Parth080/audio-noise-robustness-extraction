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

## 2. Noise robustness baseline

*Pending.*

## 3. LoRA and DPO comparisons

*Pending.*
