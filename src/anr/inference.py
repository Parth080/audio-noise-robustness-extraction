"""Bounded, overlapping transcription of an audio file."""

from __future__ import annotations

import argparse
import gc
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

from anr.audio import preprocess
from anr.metrics import normalize_text, parse_extraction
from anr.slu import MAX_TRANSCRIPT_CHARS

MAX_FILE_SECONDS = 600
EXTRACTOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EXTRACTOR_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def chunk_windows(frames: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Yield half-open windows, stopping as soon as one reaches the end."""
    if frames < 1 or size < 1 or not 0 <= overlap < size:
        raise ValueError("audio and chunk size must be positive, with overlap smaller than the chunk")
    for start in range(0, frames, size - overlap):
        end = min(start + size, frames)
        yield start, end
        if end == frames:
            break


def merge_overlap(left: str, right: str, overlap_seconds: float) -> str:
    """Remove the longest exact word overlap near the boundary, while keeping original spelling."""
    before, after = left.split(), right.split()

    def normalized(word: str) -> str:
        return "".join(
            c for c in unicodedata.normalize("NFC", word).casefold() if unicodedata.category(c)[0] in "LMN"
        )

    limit = min(len(before), len(after), math.ceil(overlap_seconds * 8), 32)
    tail, head = [normalized(w) for w in before[-limit:]], [normalized(w) for w in after[:limit]]
    for count in range(limit, 0, -1):
        if count == 1 and len(after) != 1 and len(before) != 1:
            continue
        if all(head[:count]) and tail[-count:] == head[:count]:
            return " ".join(before + after[count:])
    return " ".join(before + after)


def audio_info(path: Path):
    info = sf.info(path)
    if not 8_000 <= info.samplerate <= 192_000 or not 1 <= info.channels <= 8:
        raise ValueError("audio must use 8–192 kHz and 1–8 channels")
    if not 0 < info.frames <= MAX_FILE_SECONDS * info.samplerate:
        raise ValueError(f"audio duration must be greater than zero and at most {MAX_FILE_SECONDS} seconds")
    return info


def transcribe_file(
    path: Path,
    transcribe: Callable[[np.ndarray], str],
    chunk_seconds: float,
    overlap_seconds: float,
    timeout_seconds: float,
) -> dict:
    if (
        not 1 <= chunk_seconds <= 30
        or not 0 <= overlap_seconds <= chunk_seconds - 1
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("use a 1–30 s chunk, at least 1 s of stride and a positive timeout")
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
                frames = audio.read(end - start, dtype="float32", always_2d=True)
                if len(frames) != end - start or not np.isfinite(frames).all():
                    raise ValueError("short read or nonfinite samples")
                samples = preprocess(frames, rate)
                preprocess_seconds += time.perf_counter() - t0
                text = transcribe(samples).strip()
            except (ValueError, RuntimeError) as error:
                rec.update(status="error", error=str(error), seconds=time.perf_counter() - t0)
                chunks.append(rec)
                previous_end = None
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="one recording of up to 10 minutes")
    parser.add_argument("--lang", choices=("en", "hi", "mr"), required=True)
    parser.add_argument("--adapter", help="local Whisper adapter directory")
    parser.add_argument("--extractor", help="local Qwen extractor adapter directory, English only")
    parser.add_argument("--chunk-seconds", type=float, default=25)
    parser.add_argument("--overlap-seconds", type=float, default=2)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=180,
        help="processing budget after loading Whisper, checked between model calls",
    )
    parser.add_argument("--cuda-memory-gib", type=float, default=12)
    args = parser.parse_args()
    if (
        not 1 <= args.chunk_seconds <= 30
        or not 0 <= args.overlap_seconds <= args.chunk_seconds - 1
        or not math.isfinite(args.timeout_seconds)
        or args.timeout_seconds <= 0
        or not math.isfinite(args.cuda_memory_gib)
        or args.cuda_memory_gib <= 0
    ):
        parser.error("invalid chunk, overlap, timeout or CUDA memory limit")
    if args.extractor and args.lang != "en":
        parser.error("the intent extractor supports English")
    for adapter in (args.adapter, args.extractor):
        if adapter and not (Path(adapter) / "adapter_config.json").is_file():
            parser.error(f"adapter_config.json missing from {adapter}")
    try:
        audio_info(args.audio)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    import torch

    from anr.asr import Decoding, WhisperASR, pick_device_and_dtype
    from anr.asr_config import MODEL, MODEL_REVISION
    from anr.slu import IntentExtractor

    started = time.perf_counter()
    device, dtype, _ = pick_device_and_dtype()
    if device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cuda_memory_gib * 2**30 / total))
        torch.cuda.reset_peak_memory_stats()
    model = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter=args.adapter)
    loaded = time.perf_counter()
    decoding = Decoding()
    result = transcribe_file(
        args.audio,
        lambda samples, asr=model: asr.transcribe([samples], args.lang, decoding)[0][0],
        args.chunk_seconds,
        args.overlap_seconds,
        args.timeout_seconds,
    )
    del model
    gc.collect()

    normalized = normalize_text(result["transcript"], args.lang)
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
