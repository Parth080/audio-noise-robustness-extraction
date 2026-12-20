# Failure modes

Each entry gives the category, a concrete example (grid or clip ID), what was expected, what the model produced, how often it happens, and the settings. Unless stated otherwise:
- **Baseline** is Whisper large-v3-turbo, run `baseline-mac-20261220T115912Z`.
- **LoRA** is adapter `lora-mix-20261220T153615Z`, evaluated in run `lora-mix-mac-20261220T182530Z`.
- Both runs use greedy decoding, forced language, the laptop (MPS, FP16), and the `norm-v2` scorer.

## 1. Repetition loops under heavy noise

| | |
|---|---|
| Example | `kathbath-mr-844424933512402-421-m@0dB` (Marathi, noise `5-219379-A-11`) |
| Expected | हा पहिल्यांदा डी आर पी मधल्या एका झेड … |
| Baseline output | अप्सक्टारी ने लिए लिए लिए लिए लिए लिए लिए लिए … (the same word to the end of the output) |
| Frequency | A word or 2–3-word phrase repeated ≥ 4 times in a row: **83** of 21,280 baseline outputs, 45 of them Marathi at 0 dB. **6** with LoRA |
| Effect | Each loop adds hundreds of inserted characters. A handful of loops can dominate corpus CER/WER for a slice, and Marathi WER exceeds 100% at 0 dB |

**The LoRA adapter can still loop.** At `slurp-412-9055@0dB` (English, animal noise `5-198891-D-8`), the reference is "tell me a funny joke". The baseline output "Uh-huh." (19 character errors). The LoRA model output "is the name of the name of the name of …" (1,744 character errors). This single row turns the English 0 dB animal-noise slice from an improvement into a regression (CER 17.5% → 28.8%). English 0 dB loops go from 1 to 2.

## 2. Text invented from noise alone

| | |
|---|---|
| Example | ESC-50 test clip `5-156999-E-19`, noise only, no speech |
| Expected | Empty output |
| Baseline output | "I'm going to go." |
| Frequency | **All** 1,952 noise-only ESC-50 clips (train, devel and test folds) produce non-empty text when transcribed as English. The commonest test-fold outputs are "." (125 of 386), "you" (27), "So" (25), "Oh" (15) and "Thank you." (15) |
| Settings | `scripts/transcribe_noise.py`, forced English, greedy |
| Consequence | A downstream extractor sees plausible-looking text even when nobody spoke. These transcripts are used as the labelled abstention inputs for the extractor ([`data/slu/`](../data/slu)) |

### 2b. After LoRA training, the invented text looks like commands

On the same 386 test-fold noise-only clips, the LoRA adapter (`lora-mix-20261220T153615Z`) still produces text on every clip, but now it reads like **voice-assistant commands**: "repeat" (118), "tell me" (41), "play" (19), "what's up" (16), "google" (13), "how do i do this" (10). The baseline produced filler such as "." and "Thank you.". Training on SLURP commands shifted Whisper's prior toward command words, so silence is filled with plausible commands. For an assistant this is riskier than filler, because a downstream extractor could act on it. It is the main case the extractor's abstention (and the planned DPO step) has to handle. Transcripts: produced with `scripts/transcribe_noise.py --adapter …`, forced English, greedy.

## 3. Misrecognised content words on clean audio

| | |
|---|---|
| Example | `slurp-10053-21074@clean` |
| Expected | how do i make pizza |
| Baseline output | How do I make pasta? |
| Frequency | Part of the 11.8% clean English baseline WER; the LoRA adapter reduces clean WER to 7.5% |
| Note | The output is fluent and plausible, so a downstream slot would be confidently wrong rather than visibly garbled |

## 4. Spelling variants counted as errors

| | |
|---|---|
| Example | `slurp-10093-7868@clean` |
| Expected | how is lasagne made |
| Baseline output | How is lasagna made? |
| Scope | Whisper's English normalizer maps numbers ("five am" → "5 am") and its British/American spelling list, but not every variant. Remaining variants such as lasagne/lasagna count as substitutions. No custom rules are added, to keep the standard normalizer comparable with published results |

## 5. Script and number conventions in Hindi/Marathi references

| | |
|---|---|
| Example | FLEURS Hindi feasibility run `feas-20261219T072731Z` |
| Expected | अंडरवॉटर टोपोलॉजी … / 1963 में … |
| Output | underwater topology … / एक अजार नौसो तिरसट में … |
| Scope | Whisper writes English loanwords in Latin script, and numbers as words, where references use Devanagari and digits. Both count as errors at character level. Seen in the FLEURS feasibility run; not separately measured on Kathbath |

## 6. Extractor shortcut: refusing on formatting, not content (fixed in prompt v2)

| | |
|---|---|
| Model | Extractor `slu-qwen15-20261220T203659Z` (Qwen2.5-1.5B-Instruct + LoRA, prompt `slu-prompt-v1`) |
| Cause | Training commands were SLURP gold text (lowercase, no punctuation), while abstain examples were Whisper output on noise ("Thank you.", "Okay."). The model learned "capitalised or punctuated = refuse" |
| Evidence | The same 400 clean-audio commands transcribed by baseline Whisper: **40.0%** false refusals as written, **0.8%** after lowercasing and removing punctuation. Noise-only abstention went from 99.2% to 75.6% |
| Effect | Pipeline comparisons between ASR checkpoints measured their output *formatting*. The LoRA Whisper writes lowercase like SLURP, so it looked better on false refusals and much worse on abstention (7.3%) for that reason alone. Eval runs `slu-on-baseline-20261220T212700Z` and `slu-on-lora-mix-20261220T213023Z` are superseded |
| Fix | Prompt `slu-prompt-v2` normalizes every transcript (training and evaluation) before the extractor sees it, and the extractor is retrained |

## 7. Mac vs T4 decoding differences

Not a model failure, but it limits reproducibility. The same baseline on a Kaggle T4 and on the laptop (MPS) agrees on corpus metrics to within 1.5 points, but **6.2% of transcripts differ** (20% for Marathi at 0 dB): small FP16 differences change greedy decoding on uncertain outputs. All checkpoint comparisons in [BENCHMARKS.md](BENCHMARKS.md) therefore use one device.
