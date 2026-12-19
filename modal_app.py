"""Modal runner for this project: one app, one volume, cheapest sufficient GPU.

Usage (always with the project's own profile):
  MODAL_PROFILE=parth-abhang modal run modal_app.py::stage
  MODAL_PROFILE=parth-abhang modal run modal_app.py::evaluate --run-name baseline [--limit-utts 20]

The volume holds the packed data snapshot from the HF repo, the Hugging Face model
cache (weights are downloaded once), and run outputs. Every GPU function has a hard
timeout. Runs refuse to start from a dirty git tree, so results map to a commit.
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
    .env({"HF_HOME": str(VOL / "hf-cache"), "PYTHONPATH": str(ROOT / "src"), "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", str(ROOT / "src"))
    .add_local_dir("scripts", str(ROOT / "scripts"))
    .add_local_dir("configs", str(ROOT / "configs"))
)


def _hf_env() -> None:
    import os

    os.environ.setdefault("HF_TOKEN", os.environ.get("HF_API_TOKEN", ""))


def _periodic_commit(stop: threading.Event, every_s: int = 300) -> None:
    while not stop.wait(every_s):
        volume.commit()


@app.function(image=image, volumes={str(VOL): volume}, secrets=[hf_secret], cpu=2, memory=4096, timeout=1800)
def stage_data(model_id: str, model_revision: str) -> dict:
    """CPU only: copy the HF data snapshot into the volume and pre-fetch model weights."""
    from huggingface_hub import snapshot_download

    _hf_env()
    snapshot_download(HF_REPO, allow_patterns=["data/**"], local_dir=str(DATA))
    snapshot_download(model_id, revision=model_revision)
    volume.commit()
    files = sorted(str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file() and ".cache" not in p.parts)
    return {"n_files": len(files), "bytes": sum((DATA / f).stat().st_size for f in files)}


@app.function(image=image, gpu="T4", volumes={str(VOL): volume}, secrets=[hf_secret], cpu=2, memory=8192,
              timeout=3 * 3600)
def eval_asr(args: list[str], run_name: str, code_commit: str, upload: bool) -> dict:
    """T4: run scripts/eval_asr.py on the volume data; outputs go to the volume, then HF."""
    import json

    import torch

    _hf_env()
    print("gpu:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), flush=True)
    stop = threading.Event()
    threading.Thread(target=_periodic_commit, args=(stop,), daemon=True).start()
    cmd = ["python", "scripts/eval_asr.py", "--utterances", str(DATA / "data/manifests/utterances.jsonl"),
           "--audio", str(DATA / "data/audio"), "--out", str(RUNS), "--run-name", run_name, *args]
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
    finally:
        stop.set()
        volume.commit()
    run_dir = max((p for p in RUNS.iterdir() if p.name.startswith(run_name)), key=lambda p: p.stat().st_mtime)
    info = json.loads((run_dir / "run.json").read_text())
    info.update(code_commit=code_commit, runner="modal", modal_app=APP_NAME)
    (run_dir / "run.json").write_text(json.dumps(info, indent=2))
    volume.commit()
    if upload:
        from huggingface_hub import HfApi

        files = sorted(p.name for p in run_dir.iterdir())
        assert set(files) <= {"run.json", "predictions.jsonl", "metrics.json", "metrics.csv"}, files
        HfApi().upload_folder(repo_id=HF_REPO, folder_path=str(run_dir), path_in_repo=f"runs/{run_dir.name}",
                              commit_message=f"Add eval run {run_dir.name} (code {code_commit[:7]}, Modal T4)")
    return {"run_id": run_dir.name, "status": info.get("status"), "wall_seconds": info.get("wall_seconds"),
            "peak_vram_gb": info.get("peak_vram_gb"), "status_counts": info.get("status_counts")}


def _clean_commit() -> str:
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=False).returncode != 0:
        raise SystemExit("uncommitted changes: commit first so the run maps to a commit")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


@app.local_entrypoint()
def stage():
    from anr.asr_config import MODEL, MODEL_REVISION

    print(stage_data.remote(MODEL, MODEL_REVISION))


@app.local_entrypoint()
def evaluate(run_name: str, grid: str = "data/manifests/grid_test.jsonl", limit_utts: int = 0, batch_size: int = 32,
             run_id: str = "", upload: bool = True):
    commit = _clean_commit()
    args = ["--grid", str(DATA / grid), "--batch-size", str(batch_size)]
    if limit_utts:
        args += ["--limit-utts", str(limit_utts)]
    if run_id:
        args += ["--run-id", run_id]
    print(eval_asr.remote(args, run_name, commit, upload))
