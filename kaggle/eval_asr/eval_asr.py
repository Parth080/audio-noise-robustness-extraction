# Kaggle ASR evaluation (GPU): fetch packed audio and manifests from the HF repo, run scripts/eval_asr.py
# with kaggle/eval_asr/config.json, and upload the run directory to HF runs/<run_id>/.
# config.json: run_name, grid (manifest path inside the HF repo), limit_utts (smoke test or null),
# batch_size, adapter (local Whisper adapter path or null; it is not downloaded from HF).
# kaggle/common.py is prepended to this file by kaggle/push_kernel.sh; see its docstring.

import json

load_hf_token()
sha = setup_code(["soxr", "jiwer", "pyyaml"])
cfg = load_config("eval_asr")
print("config:", cfg)

from huggingface_hub import HfApi, snapshot_download

data = Path(snapshot_download(HF_REPO, allow_patterns=["data/**"], local_dir="/tmp/hfdata"))
cmd = [
    sys.executable,
    "scripts/eval_asr.py",
    "--grid",
    str(data / cfg["grid"]),
    "--utterances",
    str(data / "data/manifests/utterances.jsonl"),
    "--audio",
    str(data / "data/audio"),
    "--out",
    str(WORK / "runs"),
    "--run-name",
    cfg["run_name"],
    "--batch-size",
    str(cfg["batch_size"]),
]
if cfg.get("limit_utts"):
    cmd += ["--limit-utts", str(cfg["limit_utts"])]
if cfg.get("adapter"):
    cmd += ["--adapter", cfg["adapter"]]
run(cmd, f"{cfg['run_name']}.log")

# The run id carries a timestamp, so the newest directory is the run just made.
run_dir = max((WORK / "runs").iterdir(), key=lambda p: p.stat().st_mtime)
info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
info["code_commit"] = sha
(run_dir / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
files = sorted(p.name for p in run_dir.iterdir())
print("uploading", run_dir.name, files)
if not set(files) <= {"run.json", "predictions.jsonl", "metrics.json", "metrics.csv"}:
    raise SystemExit(f"refusing to upload unexpected files: {files}")
HfApi().upload_folder(
    repo_id=HF_REPO,
    folder_path=str(run_dir),
    path_in_repo=f"runs/{run_dir.name}",
    commit_message=f"Add eval run {run_dir.name} (code {sha[:7]})",
)
print("done", run_dir.name)
