"""Serve a local microphone and Whisper checkpoint comparison dashboard."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import threading
from contextlib import nullcontext
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import soundfile as sf

from anr.asr_config import MODEL, MODEL_REVISION
from anr.audio import SAMPLE_RATE, preprocess

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "dashboard"
HF_REPO = "Parth0124/audio-noise-robustness-extraction"
MAX_CLIP_SECONDS = 30
MAX_BODY_BYTES = 10 * 1024**2
LANGUAGES = ("en", "hi", "mr")
MODELS = {
    "original": ("Original Whisper", "Pretrained base", None),
    "lora": ("LoRA", "Adapted to noisy speech", "lora-mix-20261220T153615Z"),
    "dpo-v1": ("DPO v1", "First preference-tuned checkpoint", "dpo-whisper-20261221T065756Z"),
    "dpo-v2": ("DPO v2", "Second preference-tuned checkpoint", "dpo-v2-whisper-20261221T135305Z"),
    "lora-smoke": ("LoRA smoke", "Early training checkpoint", "lora-smoke-20261220T134846Z"),
}
BENCHMARK = "pipeline-t4-a36c8cb"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/pcm-worklet.js": ("pcm-worklet.js", "text/javascript; charset=utf-8"),
}
logger = logging.getLogger(__name__)


def adapter_path(run: str) -> str:
    return f"adapters/{run}/adapter"


def fetch_inputs(root: Path) -> None:
    from huggingface_hub import snapshot_download

    files = [f"{adapter_path(run)}/{name}" for _, _, run in MODELS.values() if run
             for name in ("adapter_config.json", "adapter_model.safetensors")]
    files += [f"runs/{BENCHMARK}-{key}/{name}" for key in MODELS if key != "lora-smoke"
              for name in ("asr/metrics.csv", "slu/metrics.json")]
    missing = [f for f in files if not (root / f).is_file()]
    if missing:
        snapshot_download(HF_REPO, local_dir=root, allow_patterns=missing)
    if any(not (root / f).is_file() for f in files):
        raise RuntimeError("Some required dashboard inputs are missing from Hugging Face.")


def read_clip(body: bytes) -> np.ndarray:
    try:
        with sf.SoundFile(BytesIO(body)) as audio:
            if audio.format not in {"WAV", "WAVEX"}:
                raise ValueError("Expected WAV audio.")
            if not 8_000 <= audio.samplerate <= 192_000 or audio.channels not in (1, 2):
                raise ValueError("Use mono or stereo audio between 8 and 192 kHz.")
            rate = audio.samplerate
            if not 0 < audio.frames <= rate * MAX_CLIP_SECONDS:
                raise ValueError("Choose a recording that is at most 30 seconds long.")
            data = audio.read(dtype="float32", always_2d=True)
            if len(data) != audio.frames or not np.isfinite(data).all():
                raise ValueError("The WAV recording is incomplete or invalid.")
    except sf.LibsndfileError as exc:
        raise ValueError("The recording could not be read as WAV audio.") from exc
    return preprocess(data, rate)[: MAX_CLIP_SECONDS * SAMPLE_RATE]


class Comparison:
    def __init__(self, root: Path):
        self.root = root
        self.asr = None

    def load(self) -> str:
        if self.asr is not None:
            return self.asr.device

        from peft import PeftModel

        from anr.asr import WhisperASR, pick_device_and_dtype

        checkpoints = {key: self.root / adapter_path(run) for key, (_, _, run) in MODELS.items() if run}
        for key, path in checkpoints.items():
            if not all((path / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")):
                raise FileNotFoundError(f"Missing {MODELS[key][0]} weights. Start the dashboard with --fetch.")
        device, dtype, _ = pick_device_and_dtype()
        asr = WhisperASR(MODEL, MODEL_REVISION, device, dtype)
        model = PeftModel.from_pretrained(asr.model, str(checkpoints["lora"]), adapter_name="lora")
        for key, path in checkpoints.items():
            if key != "lora":
                model.load_adapter(str(path), adapter_name=key, is_trainable=False)
        asr.model = model.eval()
        self.asr = asr
        return device

    def transcribe(self, audio: np.ndarray, language: str, key: str) -> tuple[str, float]:
        from anr.asr import Decoding

        asr = self.asr
        assert asr is not None
        model = asr.model
        if key != "original":
            model.set_adapter(key)
        with model.disable_adapter() if key == "original" else nullcontext():
            texts, elapsed = asr.transcribe([audio], language, Decoding())
        return texts[0], elapsed


def benchmark_rows(root: Path) -> list[dict]:
    rows = []
    for key in MODELS:
        run = root / f"runs/{BENCHMARK}-{key}"
        csv_path = run / "asr/metrics.csv"
        slu_path = run / "slu/metrics.json"
        if not csv_path.is_file() or not slu_path.is_file():
            continue
        with csv_path.open(newline="") as stream:
            cer = {r["lang"]: float(r["cer"]) for r in csv.DictReader(stream)
                   if r["slice"] == "tier" and r["snr_tier"] == "0"}
        slu = json.loads(slu_path.read_text())["slices"]
        noise = slu["kind=noise_only"]
        rows.append({"key": key, "cer": cer, "intent": slu["tier=0"]["intent_accuracy"],
                     "slots": slu["tier=0"]["slot_f1"], "refused": noise["abstain_on_unintelligible"],
                     "noise": noise["n_unintelligible"]})
    return rows


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, port: int, root: Path):
        super().__init__(("127.0.0.1", port), DashboardHandler)
        self.comparison = Comparison(root)
        self.run_lock = threading.Lock()
        self.benchmarks = benchmark_rows(root)
        self.examples_dir = root / "dashboard_examples"
        index = self.examples_dir / "index.json"
        examples = json.loads(index.read_text()) if index.is_file() else []
        self.examples = {item["id"]: item for item in examples
                         if re.fullmatch(r"[a-z0-9-]+", item["id"])
                         and (self.examples_dir / f"{item['id']}.wav").is_file()}
        self.hosts = {f"{host}:{self.server_port}" for host in ("127.0.0.1", "localhost")}


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def _response(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: HTTPStatus, value: dict) -> None:
        self._response(status, "application/json; charset=utf-8", json.dumps(value).encode())

    def _local_request(self) -> bool:
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in self.server.hosts and origin in {None, f"http://{host}"}:
            return True
        self._json(HTTPStatus.FORBIDDEN, {"error": "Open the dashboard from its local address."})
        return False

    def do_GET(self) -> None:
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        if path in STATIC:
            filename, mime = STATIC[path]
            self._response(HTTPStatus.OK, mime, (ASSETS / filename).read_bytes())
        elif path == "/api/info":
            models = [{"key": key, "name": name, "description": description}
                      for key, (name, description, _) in MODELS.items()]
            examples = [{key: item[key] for key in ("id", "title", "reference", "lang")}
                        for item in self.server.examples.values()]
            self._json(HTTPStatus.OK, {"models": models, "benchmarks": self.server.benchmarks,
                                       "examples": examples, "max_seconds": MAX_CLIP_SECONDS})
        elif path.startswith("/api/examples/") and path.removeprefix("/api/examples/") in self.server.examples:
            sample = self.server.examples_dir / f"{path.removeprefix('/api/examples/')}.wav"
            self._response(HTTPStatus.OK, "audio/wav", sample.read_bytes())
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})

    def do_POST(self) -> None:
        if not self._local_request():
            return
        target = urlsplit(self.path)
        if target.path != "/api/transcribe":
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        language = parse_qs(target.query).get("lang", [""])[0]
        size = self.headers.get("Content-Length", "")
        if (language not in LANGUAGES or self.headers.get_content_type() != "audio/wav"
                or not size.isascii() or not size.isdigit() or len(size) > 8 or not 0 < int(size) <= MAX_BODY_BYTES):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Send a WAV clip and select English, Hindi, or Marathi."})
            return
        if not self.server.run_lock.acquire(blocking=False):
            self._json(HTTPStatus.CONFLICT, {"error": "The dashboard is already comparing a recording."})
            return
        try:
            audio = read_clip(self.rfile.read(int(size)))
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        else:
            self._compare(audio, language)
        finally:
            self.server.run_lock.release()

    def _compare(self, audio: np.ndarray, language: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        def emit(event: str, **fields) -> None:
            self.wfile.write((json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        try:
            emit("loading")
            try:
                device = self.server.comparison.load()
            except FileNotFoundError as exc:
                emit("error", message=str(exc))
                return
            except (ImportError, OSError, RuntimeError, ValueError):
                logger.exception("Could not load Whisper")
                emit("error", message="The models could not load. Check the dashboard terminal for details.")
                return
            emit("ready", device=device)
            for key in MODELS:
                emit("running", model=key)
                try:
                    text, elapsed = self.server.comparison.transcribe(audio, language, key)
                except (RuntimeError, ValueError):
                    logger.exception("Transcription failed for %s", key)
                    emit("failed", model=key, message="Transcription failed for this model.")
                else:
                    emit("result", model=key, text=text, seconds=round(elapsed, 3))
            emit("done")
        except (BrokenPipeError, ConnectionResetError):
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/hf")
    parser.add_argument("--fetch", action="store_true", help="download missing adapters and benchmark metrics")
    args = parser.parse_args()
    if args.fetch:
        fetch_inputs(args.artifacts)
    with DashboardServer(args.port, args.artifacts) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
