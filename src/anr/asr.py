"""Whisper transcription with fixed, logged decoding settings.

Usage:
    device, dtype, device_info = pick_device_and_dtype()
    asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype, adapter="path/to/lora")
    texts, seconds = asr.transcribe(list_of_16khz_float32_clips, "hi", Decoding())

Clips must be canonical audio (see anr.audio) of at most 30 s; anr.inference handles
longer files.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from anr.audio import SAMPLE_RATE

LANG_NAMES = {"en": "english", "hi": "hindi", "mr": "marathi"}  # language code -> Whisper language name
MAX_SECONDS = 30.0  # Whisper's input window; longer clips go through chunked inference


@dataclass(frozen=True)
class Decoding:
    """Decoding settings passed to `generate` (greedy by default) and logged with each run."""

    num_beams: int = 1
    do_sample: bool = False
    max_new_tokens: int = 440  # 448 positions minus the forced prompt tokens
    task: str = "transcribe"

    def to_dict(self) -> dict:
        return asdict(self)


def pick_device_and_dtype() -> tuple[str, torch.dtype, dict]:
    """Return (device, dtype, device info), preferring CUDA, then Apple MPS, then CPU.

    Half precision is FP16 rather than BF16 because the T4 (sm_75) used for the experiments
    has no BF16 support; the CPU path stays in FP32.
    """
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        info = {
            "device_name": torch.cuda.get_device_name(0),
            "capability": f"{cap[0]}.{cap[1]}",
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        }
        return "cuda", torch.float16, info
    if torch.backends.mps.is_available():
        return "mps", torch.float16, {"device_name": "apple-mps"}
    return "cpu", torch.float32, {"device_name": "cpu"}


class WhisperASR:
    """Pinned Whisper checkpoint, optionally with a LoRA adapter, in eval mode on one device."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str,
        dtype: torch.dtype,
        adapter: str | None = None,
        merge_adapter: bool = False,
    ):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, revision=revision, dtype=dtype)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            if merge_adapter:  # faster generation; numerics differ slightly from the unmerged adapter
                model = model.merge_and_unload()
        self.model = model.to(device).eval()
        self.device, self.dtype = device, dtype

    @torch.inference_mode()
    def transcribe(self, audios: list[np.ndarray], lang: str, decoding: Decoding) -> tuple[list[str], float]:
        """Transcribe one batch in a known language. Returns (stripped texts, wall seconds)."""
        if any(len(a) > MAX_SECONDS * SAMPLE_RATE for a in audios):
            # eval_asr.py records this message as the skip reason, so keep it stable.
            raise ValueError("clip longer than 30 s; use chunked inference")
        t0 = time.perf_counter()
        feats = self.processor(audios, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        ids = self.model.generate(
            feats.input_features.to(self.device, self.dtype),
            language=LANG_NAMES[lang],
            task=decoding.task,
            num_beams=decoding.num_beams,
            do_sample=decoding.do_sample,
            max_new_tokens=decoding.max_new_tokens,
        )
        texts = self.processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if self.device == "cuda":
            torch.cuda.synchronize()  # so the wall time covers all queued GPU work
        return [t.strip() for t in texts], time.perf_counter() - t0
