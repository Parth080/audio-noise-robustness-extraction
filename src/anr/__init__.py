"""Audio noise robustness: noisy speech recognition and intent/slot extraction.

Modules:
    audio          canonical preprocessing (mono, 16 kHz, float32)
    mixing         deterministic speech + noise mixing at a target SNR
    asr            Whisper wrapper with fixed decoding settings
    inference      chunked transcription of one file (the `anr-transcribe` CLI)
    metrics        text normalization, WER/CER, extraction parsing and scoring
    scoring        per-slice ASR metrics for a run directory
    slu            intent/slot extractor prompt, targets and model wrapper
    train_data     Whisper training examples, labels and batching
    checkpointing  resumable training checkpoints
    data           dataset loaders, splits, the frozen test grid and packed audio
"""

__version__ = "0.1.0"
