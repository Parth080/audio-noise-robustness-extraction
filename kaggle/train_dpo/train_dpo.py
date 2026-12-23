# Kaggle DPO training (GPU): fetch audio, manifests and the SFT adapter from the HF repo, then
# run scripts/train_dpo.py with kaggle/train_dpo/config.json (pairs also come from HF data/dpo/).
# Checkpoints (and reference log-probs) are mirrored to HF for cross-session resume; the final
# adapter goes to HF adapters/<run_id>/.
# `kaggle/common.py` is prepended to this file by kaggle/push_kernel.sh.

import json
import time
from datetime import UTC, datetime

import yaml

load_hf_token()
sha = setup_code(["transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0", "soxr", "jiwer", "pyyaml"])
cfg = json.loads((CODE_DIR / "kaggle" / "train_dpo" / "config.json").read_text())
train_cfg = yaml.safe_load((CODE_DIR / cfg["config"]).read_text())
print("config:", cfg)

from huggingface_hub import snapshot_download

data = Path(
    snapshot_download(
        HF_REPO,
        allow_patterns=["data/manifests/*", "data/dpo/*", "data/audio/**", f"{cfg['sft_adapter']}/*"],
        local_dir="/tmp/hfdata",
    )
)
run_id = cfg["run_id"] or datetime.now(UTC).strftime(f"{train_cfg['run_name']}-%Y%m%dT%H%M%SZ")
runs = WORK / "runs"
run_dir = runs / run_id
validation = cfg.get("validation")
hub = HubCheckpoints(run_id, run_dir, keep_candidate_adapters=bool(validation))
if cfg["run_id"]:
    hub.restore()
hub.start()
cmd = [
    sys.executable,
    "scripts/train_dpo.py",
    "--config",
    cfg["config"],
    "--data-root",
    str(data),
    "--pairs",
    str(data / cfg["pairs"]),
    "--sft-adapter",
    str(data / cfg["sft_adapter"]),
    "--out",
    str(runs),
    "--run-id",
    run_id,
    "--code-commit",
    sha,
]
if cfg.get("stop_after_steps"):
    cmd += ["--stop-after-steps", str(cfg["stop_after_steps"])]
t0 = time.time()
try:
    run(cmd, f"{run_id}.log")
    if validation and not cfg.get("stop_after_steps"):
        run(
            [
                sys.executable,
                "scripts/select_dpo_checkpoint.py",
                "--run-dir",
                str(run_dir),
                "--data-root",
                str(data),
                "--sft-adapter",
                str(data / cfg["sft_adapter"]),
                "--limit-utts",
                str(validation["limit_utts_per_language"]),
                "--minimum-noise-no-words",
                str(validation["minimum_noise_no_words"]),
            ],
            f"{run_id}-validation.log",
        )
        result = json.loads((run_dir / "validation.json").read_text())
        metadata = json.loads((run_dir / "run.json").read_text())
        metadata["selected_checkpoint"] = result["selected"]["checkpoint"]
        (run_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
except BaseException:
    hub.stop_sync()
    raise
info = hub.finish(sha, cfg.get("keep_checkpoints_on_hf", False))
print(json.dumps({"run_id": run_id, "status": info.get("status"), "seconds": round(time.time() - t0)}))
