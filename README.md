# Audio Noise Robustness

Whisper transcription for English, Hindi and Marathi, with an English intent and slot extractor.

## Install and test

```sh
uv sync --all-extras
uv run pytest
```

## Fetch experiment inputs

Authenticate with Hugging Face using `hf auth login` or a locally supplied `HF_TOKEN`, then fetch the input manifests and preference pairs. Add `--audio` to fetch the packed shards for training or evaluation.

```sh
uv run python scripts/fetch_data.py
```

The private [Hugging Face repository](https://huggingface.co/Parth0124/audio-noise-robustness-extraction) holds the data, model adapters, run artifacts and benchmark reports. Use `--help` on the entry points in `scripts/` for their arguments.
