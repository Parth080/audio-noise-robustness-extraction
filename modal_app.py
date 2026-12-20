"""Modal runner for this project: GPU work only, one app, one volume, cheapest sufficient GPU.

Everything that can run on the laptop (data prep, scoring, evaluation, plots) runs there;
Modal hosts only GPU jobs (training). There are no CPU-only Modal functions: a GPU job
fetches the data it needs into the volume on first use, and later runs reuse it.

Always run with the project's own profile:  MODAL_PROFILE=parth-abhang modal run modal_app.py::<entrypoint>
Spend for this app only:                     MODAL_PROFILE=parth-abhang python scripts/modal_spend.py

The volume holds the data snapshot from the HF repo, the Hugging Face model cache
(weights downloaded once) and run outputs. Every GPU function has a hard timeout.
Runs refuse to start from a dirty git tree, so results map to a commit.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import modal

APP_NAME = "audio-noise-robustness-extraction"
HF_REPO = "Parth0124/audio-noise-robustness-extraction"
VOL = Path("/vol")
DATA = VOL / "hfdata"
RUNS = VOL / "runs"
ROOT = Path("/root/project")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(f"{APP_NAME}-hf")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.16.0", "transformers==5.27.1", "accelerate==1.16.0", "peft==0.22.0", "numpy==2.4.6",
        "soxr==1.2.0", "soundfile==0.14.0", "jiwer==4.0.0", "pyarrow==26.0.1", "huggingface-hub==2.8.0",
        "pyyaml==6.0.5",
    )
    .env({"HF_HOME": str(VOL / "hf-cache"), "PYTHONPATH": str(ROOT / "src"), "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("src", str(ROOT / "src"))
    .add_local_dir("scripts", str(ROOT / "scripts"))
    .add_local_dir("configs", str(ROOT / "configs"))
)


def _hf_env() -> None:
    import os

    os.environ.setdefault("HF_TOKEN", os.environ.get("HF_API_TOKEN", ""))


def _ensure_data(patterns: list[str]) -> None:
    """Inside a GPU job: download only the needed HF data files into the volume, once."""
    from huggingface_hub import snapshot_download

    snapshot_download(HF_REPO, allow_patterns=patterns, local_dir=str(DATA))
    volume.commit()


def _periodic_commit(stop: threading.Event, every_s: int = 300) -> None:
    while not stop.wait(every_s):
        volume.commit()


def _clean_commit() -> str:
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=False).returncode != 0:
        raise SystemExit("uncommitted changes: commit first so the run maps to a commit")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


TRAIN_DATA = ["data/manifests/*", "data/audio/**"]


@app.function(image=image, gpu="T4", volumes={str(VOL): volume}, secrets=[hf_secret], cpu=2, memory=12288,
              timeout=45 * 60)
def train_smoke(code_commit: str, stop_after: int = 12) -> dict:
    """T4 smoke test: train, stop at `stop_after`, restart the process, resume to the end of one epoch."""
    import json
    from datetime import UTC, datetime

    import torch

    _hf_env()
    print("gpu:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), flush=True)
    _ensure_data(TRAIN_DATA)
    run_id = datetime.now(UTC).strftime("lora-smoke-%Y%m%dT%H%M%SZ")
    base = ["python", "scripts/train_asr.py", "--config", "configs/train_asr_smoke.yaml", "--data-root", str(DATA),
            "--out", str(RUNS), "--run-id", run_id, "--code-commit", code_commit]
    subprocess.run([*base, "--stop-after-steps", str(stop_after)], cwd=ROOT, check=True)  # process 1
    volume.commit()
    subprocess.run(base, cwd=ROOT, check=True)  # process 2: must resume from the checkpoint
    volume.commit()
    run_dir = RUNS / run_id
    return {"run_id": run_id, "run": json.loads((run_dir / "run.json").read_text()),
            "first_batch": json.loads((run_dir / "first_batch.json").read_text()),
            "log": [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text().splitlines()]}


@app.local_entrypoint()
def smoke():
    import json
    from pathlib import Path

    commit = _clean_commit()
    out = train_smoke.remote(commit)
    dest = Path("artifacts/runs") / out["run_id"]
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "smoke_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: out["run"].get(k) for k in ("status", "resumed_from", "state_not_restored", "optimizer_steps",
                                                     "peak_vram_gb", "trainable_params", "lora_modules_resolved",
                                                     "wall_seconds_this_session", "device_name")}, indent=1))
    for rec in out["log"]:
        print(rec)
    print("saved", dest / "smoke_summary.json")
