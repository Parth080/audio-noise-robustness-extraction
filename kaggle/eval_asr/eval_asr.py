# Kaggle ASR evaluation (GPU): fetch packed audio + manifests from the HF repo, run
# scripts/eval_asr.py with kaggle/eval_asr/config.json, and upload the run to HF runs/.
# `kaggle/common.py` is prepended to this file by kaggle/push_kernel.sh.

import json

load_hf_token()
sha = setup_code(["soxr", "jiwer", "pyyaml"])
cfg = json.loads((CODE_DIR / "kaggle" / "eval_asr" / "config.json").read_text())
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

run_dir = max((WORK / "runs").iterdir(), key=lambda p: p.stat().st_mtime)
info = json.loads((run_dir / "run.json").read_text())
info["code_commit"] = sha
(run_dir / "run.json").write_text(json.dumps(info, indent=2))
files = sorted(p.name for p in run_dir.iterdir())
print("uploading", run_dir.name, files)
assert set(files) <= {"run.json", "predictions.jsonl", "metrics.json", "metrics.csv"}, files
HfApi().upload_folder(
    repo_id=HF_REPO,
    folder_path=str(run_dir),
    path_in_repo=f"runs/{run_dir.name}",
    commit_message=f"Add eval run {run_dir.name} (code {sha[:7]})",
)
print("done", run_dir.name)
