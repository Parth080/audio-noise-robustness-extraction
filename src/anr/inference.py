"""Transcribe one audio file in bounded, overlapping windows (the `anr-transcribe` CLI).

The file is read window by window, each window is converted to canonical audio
(`anr.audio.preprocess`) and transcribed by Whisper, and the window transcripts are
joined after removing words repeated in the overlap. A processing budget is checked
between model calls, and a failed or late window makes the result "partial" instead of
aborting the run. With `--extractor`, the English transcript is also turned into an
intent, slots and an abstain decision by the fine-tuned Qwen extractor (`anr.slu`).

Command line:
    anr-transcribe recording.wav --lang en [--adapter DIR] [--extractor DIR]
prints one JSON object to stdout; see `anr-transcribe --help` for the fields and exit codes.

Library use: `transcribe_file(path, transcribe, ...)` accepts any callable that maps a
16 kHz float32 clip of at most 30 s to text, so it can be tested without a model.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import resource
import sys
import time
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

from anr.asr_config import MODEL
from anr.audio import preprocess

MAX_FILE_SECONDS = 600
EXTRACTOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EXTRACTOR_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

# Imported only when a model is run, so `--help` and argument checks work on a base install.
_MODEL_PACKAGES = ("torch", "transformers", "peft", "jiwer")
_INSTALL_HINT = "pip install 'audio-noise-robustness[model,eval]' (or `uv sync --all-extras` in a checkout)"


def chunk_windows(frames: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Yield half-open (start, end) frame windows, stopping as soon as one reaches the end."""
    if frames < 1 or size < 1 or not 0 <= overlap < size:
        raise ValueError("audio and chunk size must be positive, with overlap smaller than the chunk")
    for start in range(0, frames, size - overlap):
        end = min(start + size, frames)
        yield start, end
        if end == frames:
            break


def merge_overlap(left: str, right: str, overlap_seconds: float) -> str:
    """Join two window transcripts, dropping the longest exact word overlap at the boundary.

    Words are compared after NFC, case folding and removing everything but letters, marks
    and digits, but the original spelling is kept in the output. At most 8 words per second
    of overlap (and never more than 32) are considered.
    """
    before, after = left.split(), right.split()

    def normalized(word: str) -> str:
        return "".join(
            c for c in unicodedata.normalize("NFC", word).casefold() if unicodedata.category(c)[0] in "LMN"
        )

    limit = min(len(before), len(after), math.ceil(overlap_seconds * 8), 32)
    tail, head = [normalized(w) for w in before[-limit:]], [normalized(w) for w in after[:limit]]
    for count in range(limit, 0, -1):
        # One matching word is weak evidence of overlap, since short words repeat in speech;
        # accept it only when one side consists of that single word.
        if count == 1 and len(after) != 1 and len(before) != 1:
            continue
        # Words that normalize to nothing (pure punctuation) never count as a match.
        if all(head[:count]) and tail[-count:] == head[:count]:
            return " ".join(before + after[count:])
    return " ".join(before + after)


def audio_info(path: Path) -> sf._SoundFileInfo:
    """Header of a supported audio file; raises ValueError if it is outside the CLI's limits."""
    info = sf.info(path)
    if not 8_000 <= info.samplerate <= 192_000 or not 1 <= info.channels <= 8:
        raise ValueError(
            f"audio has {info.samplerate} Hz and {info.channels} channel(s); "
            "supported are 8 to 192 kHz and 1 to 8 channels"
        )
    if not 0 < info.frames <= MAX_FILE_SECONDS * info.samplerate:
        raise ValueError(
            f"audio is {info.frames / info.samplerate:.1f} s long; "
            f"it must be longer than 0 s and at most {MAX_FILE_SECONDS} s"
        )
    return info


def transcribe_file(
    path: Path,
    transcribe: Callable[[np.ndarray], str],
    chunk_seconds: float,
    overlap_seconds: float,
    timeout_seconds: float,
) -> dict:
    """Transcribe `path` window by window with `transcribe` and merge the results.

    Returns a JSON-ready dict: overall status ("complete" or "partial"), the merged
    transcript, one record per attempted window (start/end seconds, status "ok", "error"
    or "timeout", text or error, seconds), and timing statistics. A window that raises
    ValueError or RuntimeError is recorded as an error and skipped. The budget
    `timeout_seconds` starts when this function is called and is checked between windows.
    """
    if (
        not 1 <= chunk_seconds <= 30
        or not 0 <= overlap_seconds <= chunk_seconds - 1
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(
            "chunk_seconds must be 1 to 30, overlap_seconds must leave at least 1 s of stride, "
            f"and timeout_seconds must be positive (got {chunk_seconds:g}, {overlap_seconds:g}, "
            f"{timeout_seconds:g})"
        )
    started = time.perf_counter()
    deadline = started + timeout_seconds
    info = audio_info(path)
    rate = info.samplerate
    transcript, chunks = "", []
    first_text_seconds, previous_end, preprocess_seconds = None, None, 0.0
    with sf.SoundFile(path) as audio:
        for start, end in chunk_windows(
            info.frames, round(chunk_seconds * rate), round(overlap_seconds * rate)
        ):
            t0 = time.perf_counter()
            if t0 >= deadline:
                chunks.append({"start_s": start / rate, "end_s": end / rate, "status": "timeout"})
                break
            rec = {"start_s": start / rate, "end_s": end / rate}
            try:
                audio.seek(start)
                block = audio.read(end - start, dtype="float32", always_2d=True)
                if len(block) != end - start or not np.isfinite(block).all():
                    raise ValueError("short read or nonfinite samples")
                samples = preprocess(block, rate)
                preprocess_seconds += time.perf_counter() - t0
                text = transcribe(samples).strip()
            except (ValueError, RuntimeError) as error:
                rec.update(status="error", error=str(error), seconds=time.perf_counter() - t0)
                chunks.append(rec)
                previous_end = None  # nothing to de-duplicate against after a failed window
                continue
            finished = time.perf_counter()
            rec.update(status="ok", text=text, seconds=finished - t0)
            chunks.append(rec)
            overlap = max(0, (previous_end - start) / rate) if previous_end is not None else 0
            transcript = merge_overlap(transcript, text, overlap)
            previous_end = end if text else None
            if first_text_seconds is None and text:
                first_text_seconds = finished - started
            if finished > deadline:
                # Keep the text that arrived late, but mark the window so the run is partial.
                rec["status"] = "timeout"
                break

    duration = info.frames / rate
    elapsed = time.perf_counter() - started
    latencies = [c["seconds"] for c in chunks if c["status"] == "ok"]
    return {
        "status": "complete" if all(c["status"] == "ok" for c in chunks) else "partial",
        "transcript": transcript,
        "chunks": chunks,
        "audio_seconds": duration,
        "preprocessing_seconds": preprocess_seconds,
        "transcription_seconds": elapsed,
        "first_text_seconds": first_text_seconds,
        "real_time_factor": elapsed / duration,
        "chunk_p50_seconds": float(np.percentile(latencies, 50)) if latencies else None,
        "chunk_p95_seconds": float(np.percentile(latencies, 95)) if latencies else None,
    }


_EPILOG = f"""\
output:
  One JSON object on stdout: "status" ("complete" or "partial"), "transcript", one
  record per window under "chunks", timing, peak memory and, with --extractor,
  "intent", "slots", "abstain" and "abstain_reason". Without --extractor, "abstain"
  is null unless the transcript is empty or incomplete.

exit status:
  0  status is "complete"
  2  status is "partial" (a window failed or ran past the budget, or the extractor
     failed), or the arguments are invalid

Model weights are downloaded from the Hugging Face Hub on first use
({MODEL}: about 1.6 GB; {EXTRACTOR_MODEL}: about 3.1 GB).

examples:
  anr-transcribe meeting.wav --lang en
  anr-transcribe clip.flac --lang hi --adapter path/to/whisper-adapter
  anr-transcribe command.wav --lang en --adapter path/to/whisper-adapter --extractor path/to/extractor
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe a recording with Whisper in overlapping windows and, optionally,\n"
        "extract an English voice-assistant command from the transcript.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "audio",
        type=Path,
        help=f"audio file readable by libsndfile (WAV, FLAC, OGG, MP3, ...), up to {MAX_FILE_SECONDS // 60} "
        "minutes, 8-192 kHz, 1-8 channels",
    )
    parser.add_argument(
        "--lang",
        choices=("en", "hi", "mr"),
        required=True,
        help="spoken language: en (English), hi (Hindi) or mr (Marathi); it is not auto-detected",
    )
    parser.add_argument(
        "--adapter",
        metavar="DIR",
        help="local Whisper LoRA adapter directory (with adapter_config.json); "
        f"without it the base {MODEL} is used",
    )
    parser.add_argument(
        "--extractor",
        metavar="DIR",
        help="local intent/slot extractor adapter directory (with adapter_config.json); requires --lang en",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=25,
        help="window length in seconds, 1 to 30 (default: %(default)s)",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=2,
        help="overlap between consecutive windows in seconds, at most --chunk-seconds minus 1 "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=180,
        help="processing budget after loading Whisper, checked between model calls; "
        "work past it is reported as partial (default: %(default)s)",
    )
    parser.add_argument(
        "--cuda-memory-gib",
        type=float,
        default=12,
        help="cap on this process's GPU memory in GiB; ignored without CUDA (default: %(default)s)",
    )
    return parser


def _check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject invalid arguments with a specific message (exit status 2) before any model loads."""
    if not 1 <= args.chunk_seconds <= 30:
        parser.error(f"--chunk-seconds must be between 1 and 30 (got {args.chunk_seconds:g})")
    if not 0 <= args.overlap_seconds <= args.chunk_seconds - 1:
        parser.error(
            f"--overlap-seconds must be between 0 and --chunk-seconds minus 1 "
            f"({args.chunk_seconds - 1:g}) (got {args.overlap_seconds:g})"
        )
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error(f"--timeout-seconds must be a positive number (got {args.timeout_seconds:g})")
    if not math.isfinite(args.cuda_memory_gib) or args.cuda_memory_gib <= 0:
        parser.error(f"--cuda-memory-gib must be a positive number (got {args.cuda_memory_gib:g})")
    if args.extractor and args.lang != "en":
        parser.error(f"--extractor supports English only; use --lang en (got --lang {args.lang})")
    for flag, adapter in (("--adapter", args.adapter), ("--extractor", args.extractor)):
        if adapter and not (Path(adapter) / "adapter_config.json").is_file():
            parser.error(f"{flag} {adapter}: no adapter_config.json found; expected a PEFT adapter directory")
    if not args.audio.is_file():
        parser.error(f"audio file not found: {args.audio}")
    try:
        audio_info(args.audio)
    except (ValueError, RuntimeError) as error:  # soundfile raises a RuntimeError for unreadable files
        parser.error(f"cannot use {args.audio}: {error}")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    _check_args(parser, args)
    missing = [name for name in _MODEL_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise SystemExit(
            f"anr-transcribe needs {', '.join(missing)} to run the models. Install with: {_INSTALL_HINT}"
        )

    import torch

    from anr.asr import Decoding, WhisperASR, pick_device_and_dtype
    from anr.asr_config import MODEL_REVISION
    from anr.metrics import normalize_text, parse_extraction
    from anr.slu import MAX_TRANSCRIPT_CHARS, IntentExtractor

    started = time.perf_counter()
    device, dtype, _ = pick_device_and_dtype()
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_memory_gib * 2**30 / total))
        torch.cuda.reset_peak_memory_stats()
    try:
        model = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter)
    except OSError as error:  # download failure, no network, or unreadable adapter files
        raise SystemExit(f"anr-transcribe: could not load {MODEL}: {error}") from error
    loaded = time.perf_counter()
    decoding = Decoding()
    result = transcribe_file(
        args.audio,
        lambda samples, asr=model: asr.transcribe([samples], args.lang, decoding)[0][0],
        args.chunk_seconds,
        args.overlap_seconds,
        args.timeout_seconds,
    )
    del model  # free Whisper before the extractor loads
    gc.collect()

    normalized = normalize_text(result["transcript"], args.lang)
    # abstain stays None when the extractor is not run on a usable transcript.
    result.update(
        intent=None, slots=[], abstain=True if not normalized or result["status"] != "complete" else None
    )
    if result["status"] != "complete":
        result["abstain_reason"] = "incomplete_transcription"
    elif not normalized:
        result["abstain_reason"] = "no_transcribed_words"
    elif args.extractor:
        if len(normalized) > MAX_TRANSCRIPT_CHARS:
            result.update(abstain=True, abstain_reason="transcript_exceeds_command_limit")
        elif time.perf_counter() - loaded >= args.timeout_seconds:
            result.update(status="partial", abstain=True, abstain_reason="processing_timeout")
        else:
            if device == "cuda":
                torch.cuda.empty_cache()
            try:
                extractor = IntentExtractor(
                    EXTRACTOR_MODEL, EXTRACTOR_REVISION, args.extractor, device, dtype
                )
                output = extractor.generate([result["transcript"]])[0]
                parsed, error = parse_extraction(output, "en")
            except (ValueError, RuntimeError, OSError) as exc:
                result.update(
                    status="partial", abstain=True, abstain_reason="extractor_error", extractor_error=str(exc)
                )
            else:
                if time.perf_counter() - loaded >= args.timeout_seconds:
                    result.update(status="partial", abstain=True, abstain_reason="processing_timeout")
                elif parsed is None:
                    result.update(status="partial", abstain=True, abstain_reason=error)
                else:
                    result.update(
                        intent=parsed.intent,
                        slots=[{"type": k, "value": v} for k, v in parsed.slots],
                        abstain=parsed.abstain,
                    )

    # ru_maxrss is in bytes on macOS and in KiB on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(
        language=args.lang,
        device=device,
        chunk_seconds=args.chunk_seconds,
        overlap_seconds=args.overlap_seconds,
        model_load_seconds=loaded - started,
        end_to_end_seconds=time.perf_counter() - started,
        peak_rss_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
