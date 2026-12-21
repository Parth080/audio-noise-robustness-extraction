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

data = Path(snapshot_download(HF_REPO, allow_patterns=["data/manifests/*", "data/dpo/*", "data/audio/**", f"{cfg['sft_adapter']}/*"],
                              local_dir="/tmp/hfdata"))
run_id = cfg["run_id"] or datetime.now(UTC).strftime(f"{train_cfg['run_name']}-%Y%m%dT%H%M%SZ")
runs = WORK / "runs"
hub = HubCheckpoints(run_id, runs / run_id)
if cfg["run_id"]:
    hub.restore()
hub.start()
cmd = [sys.executable, "scripts/train_dpo.py", "--config", cfg["config"], "--data-root", str(data),
       "--pairs", str(data / cfg["pairs"]), "--sft-adapter", str(data / cfg["sft_adapter"]), "--out", str(runs),
       "--run-id", run_id, "--code-commit", sha]
if cfg.get("stop_after_steps"):
    cmd += ["--stop-after-steps", str(cfg["stop_after_steps"])]
t0 = time.time()
try:
    run(cmd, f"{run_id}.log")
finally:
    info = hub.finish(sha, cfg.get("keep_checkpoints_on_hf", False))
print(json.dumps({"run_id": run_id, "status": info.get("status"), "seconds": round(time.time() - t0)}))
