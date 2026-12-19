# Kaggle data preparation (CPU): download pinned corpora, verify checksums, build the
# manifests, pack the referenced audio, and upload both to the project's HF repo.
# `kaggle/common.py` is prepended to this file by kaggle/push_kernel.sh.

import json
import shutil
import time
from datetime import UTC, datetime

load_hf_token()  # noqa: F821  (defined in common.py)
sha = setup_code(["soxr", "jiwer", "pyyaml"])  # noqa: F821
t0 = time.time()

run([sys.executable, "scripts/download_data.py", "esc50", "slurp", "kathbath",  # noqa: F821
     "--kathbath-train-shards", "4"], "download.log")
t_download = time.time() - t0
run([sys.executable, "scripts/build_manifests.py", "--config", "configs/data.yaml"], "build_manifests.log")  # noqa: F821
run([sys.executable, "scripts/pack_audio.py", "--manifests", "data/manifests",  # noqa: F821
     "--raw", "artifacts/data/raw", "--out", "/tmp/packed"], "pack_audio.log")

staging = Path("/tmp/packed")  # noqa: F821
shutil.copytree(CODE_DIR / "data" / "manifests", staging / "data" / "manifests")  # noqa: F821
shutil.copytree(CODE_DIR / "data" / "manifests", WORK / "manifests")  # noqa: F821

files = sorted(p for p in staging.rglob("*") if p.is_file())
print("files to upload:")
for p in files:
    print(f"  {p.relative_to(staging)}  {p.stat().st_size / 1e6:.1f} MB")
allowed = ("data/audio/", "data/manifests/")
bad = [p for p in files if not str(p.relative_to(staging)).startswith(allowed)]
if bad:
    raise SystemExit(f"refusing to upload unexpected files: {bad}")

from huggingface_hub import HfApi

t1 = time.time()
commit = HfApi().upload_folder(
    repo_id=HF_REPO, repo_type="model", folder_path=str(staging), path_in_repo=".",  # noqa: F821
    commit_message=f"Add data manifests and packed audio (built on Kaggle from code {sha[:7]})",
    allow_patterns=["data/audio/**", "data/manifests/**"],
)
t_upload = time.time() - t1

run_info = {
    "stage": "prep_data", "status": "complete", "code_commit": sha, "hf_repo": HF_REPO,  # noqa: F821
    "hf_commit": getattr(commit, "oid", None), "finished_at": datetime.now(UTC).isoformat(),
    "seconds": {"download": round(t_download), "total": round(time.time() - t0), "upload": round(t_upload)},
    "n_files_uploaded": len(files), "bytes_uploaded": sum(p.stat().st_size for p in files),
}
(WORK / "run.json").write_text(json.dumps(run_info, indent=2))  # noqa: F821
print(json.dumps(run_info, indent=2))
