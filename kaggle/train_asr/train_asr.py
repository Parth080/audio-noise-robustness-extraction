# Kaggle LoRA training (GPU): fetch data from the HF repo, run scripts/train_asr.py with
# kaggle/train_asr/config.json, and keep the latest complete checkpoint on HF so a later
# session can resume (sessions can end). On completion, upload the adapter and run files
# to HF adapters/<run_id>/ and remove the temporary checkpoint from HF.
# `kaggle/common.py` is prepended to this file by kaggle/push_kernel.sh.

import json
import shutil
import threading
import time
from datetime import UTC, datetime

import yaml

load_hf_token()
sha = setup_code(["transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0", "soxr", "jiwer", "pyyaml"])
cfg = json.loads((CODE_DIR / "kaggle" / "train_asr" / "config.json").read_text())
train_cfg = yaml.safe_load((CODE_DIR / cfg["config"]).read_text())
print("config:", cfg)

from huggingface_hub import HfApi, snapshot_download

api = HfApi()
data = Path(snapshot_download(HF_REPO, allow_patterns=["data/manifests/*", "data/audio/**"],
                              local_dir="/tmp/hfdata"))
run_id = cfg["run_id"] or datetime.now(UTC).strftime(f"{train_cfg['run_name']}-%Y%m%dT%H%M%SZ")
runs = WORK / "runs"
run_dir = runs / run_id
remote_ckpt = f"checkpoints/{run_id}/latest"

if cfg["run_id"]:  # resuming: restore the latest checkpoint and logs saved by an earlier session
    files = [f for f in api.list_repo_files(HF_REPO) if f.startswith(f"checkpoints/{run_id}/")]
    if not files:
        raise SystemExit(f"no checkpoint on HF for {run_id}")
    snapshot_download(HF_REPO, allow_patterns=[f"checkpoints/{run_id}/**"], local_dir="/tmp/restore")
    restored = Path("/tmp/restore/checkpoints") / run_id / "latest"
    run_dir.mkdir(parents=True, exist_ok=True)
    step = json.loads((restored / "ckpt" / "meta.json").read_text())["step"]
    shutil.copytree(restored / "ckpt", run_dir / f"ckpt-{step}")
    for name in ("train_log.jsonl", "first_batch.json"):
        if (restored / name).exists():
            shutil.copy(restored / name, run_dir / name)
    print(f"restored ckpt-{step} for {run_id} from HF", flush=True)


def latest_complete():
    cks = [p for p in run_dir.glob("ckpt-*") if (p / "COMPLETE").exists()]
    return max(cks, key=lambda p: int(p.name.split("-")[1])) if cks else None


uploaded = {"step": None}


def sync_checkpoint() -> None:
    """Mirror the latest complete checkpoint (and logs) to HF, replacing the previous copy."""
    ck = latest_complete()
    if ck is None or ck.name == uploaded["step"]:
        return
    stage = Path("/tmp/ckpt_upload")
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(ck, stage / "ckpt")
    for name in ("train_log.jsonl", "first_batch.json"):
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, stage / name)
    api.upload_folder(repo_id=HF_REPO, folder_path=str(stage), path_in_repo=remote_ckpt, delete_patterns=["*"],
                      commit_message=f"Checkpoint {run_id} {ck.name} (temporary, for resume)")
    uploaded["step"] = ck.name
    print(f"synced {ck.name} to HF", flush=True)


stop = threading.Event()


def sync_loop() -> None:
    while not stop.wait(600):
        try:
            sync_checkpoint()
        except Exception as e:  # noqa: BLE001 - a failed sync must not kill training; the next attempt retries
            print("checkpoint sync failed:", type(e).__name__, e, flush=True)


threading.Thread(target=sync_loop, daemon=True).start()
cmd = [sys.executable, "scripts/train_asr.py", "--config", cfg["config"], "--data-root", str(data),
       "--out", str(runs), "--run-id", run_id, "--code-commit", sha]
if cfg.get("stop_after_steps"):
    cmd += ["--stop-after-steps", str(cfg["stop_after_steps"])]
t0 = time.time()
try:
    run(cmd, f"{run_id}.log")
finally:
    stop.set()
    sync_checkpoint()  # always leave the newest checkpoint on HF

info = json.loads((run_dir / "run.json").read_text())
info["runner"] = "kaggle"
(run_dir / "run.json").write_text(json.dumps(info, indent=2))
if info.get("status") == "complete":
    stage = Path("/tmp/adapter_upload")
    shutil.copytree(run_dir / "adapter", stage / "adapter")
    for name in ("run.json", "train_log.jsonl", "first_batch.json"):
        shutil.copy(run_dir / name, stage / name)
    files = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
    print("uploading adapter files:", files)
    api.upload_folder(repo_id=HF_REPO, folder_path=str(stage), path_in_repo=f"adapters/{run_id}",
                      commit_message=f"Add LoRA adapter {run_id} (code {sha[:7]}, Kaggle T4)")
    if not cfg.get("keep_checkpoints_on_hf"):
        api.delete_folder(path_in_repo=f"checkpoints/{run_id}", repo_id=HF_REPO,
                          commit_message=f"Remove temporary checkpoints for completed run {run_id}")
print(json.dumps({"run_id": run_id, "status": info.get("status"), "seconds": round(time.time() - t0)}))
