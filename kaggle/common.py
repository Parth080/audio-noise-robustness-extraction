"""Helpers shared by the Kaggle notebooks. Prepended to each notebook script at push time."""

import glob
import os
import subprocess
import sys
import tarfile
from pathlib import Path

CODE_DIR = Path("/tmp/anr")
WORK = Path("/kaggle/working")
HF_REPO = "Parth0124/audio-noise-robustness-extraction"


def load_hf_token() -> None:
    """Put the HF token from the attached private `hf-token` dataset into HF_TOKEN. Never printed."""
    paths = glob.glob("/kaggle/input/**/hf.env", recursive=True)
    if not paths:
        raise SystemExit("hf.env not found: attach the private hf-token dataset")
    values = {}
    for line in Path(paths[0]).read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep:
            values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    token = values.get("HF_TOKEN") or values.get("HF_API_TOKEN")
    if not token:
        raise SystemExit(f"no HF_TOKEN/HF_API_TOKEN in hf.env (keys: {sorted(values)})")
    os.environ["HF_TOKEN"] = token


def setup_code(extra_pip: list[str]) -> str:
    """Copy the committed code bundle into CODE_DIR and install extras. Returns the commit sha.

    Kaggle may auto-extract the uploaded code.tar.gz, so accept the archive or its contents.
    """
    import shutil

    CODE_DIR.mkdir(parents=True, exist_ok=True)
    bundle = glob.glob("/kaggle/input/**/code.tar.gz", recursive=True)
    if bundle:
        with tarfile.open(bundle[0]) as tf:
            tf.extractall(CODE_DIR, filter="data")
    else:
        roots = [
            Path(p).parents[2] for p in glob.glob("/kaggle/input/**/src/anr/__init__.py", recursive=True)
        ]
        if len(roots) != 1:
            raise SystemExit(f"expected one code bundle under /kaggle/input, found {roots}")
        shutil.copytree(roots[0], CODE_DIR, dirs_exist_ok=True)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    if len(commits) != 1:
        raise SystemExit(f"expected one COMMIT file, found {commits}")
    sha = Path(commits[0]).read_text().strip()
    expected = globals().get("EXPECTED_COMMIT")
    if expected and sha != expected:
        raise SystemExit(
            f"attached code bundle is {sha[:7]}, expected {expected[:7]}: Kaggle served an older "
            "dataset version; re-run after it updates"
        )
    if extra_pip:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *extra_pip], check=True)
    os.environ["PYTHONPATH"] = str(CODE_DIR / "src")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
    sys.path.insert(0, str(CODE_DIR / "src"))
    print(f"code commit {sha}", flush=True)
    return sha


def fetch_data(patterns: list[str]) -> None:
    """Download data files (manifests, transcripts, pairs) from the HF repo into CODE_DIR/data.

    Data is not in the code bundle: GitHub holds code only, HF holds data, results and models.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(HF_REPO, allow_patterns=patterns, local_dir=CODE_DIR)
    for pat in patterns:
        if not list(CODE_DIR.glob(pat)):
            raise SystemExit(f"no files on HF for {pat}")


def run(cmd: list[str], log_name: str) -> None:
    """Run a project command from the code dir, teeing output to /kaggle/working/logs."""
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    with open(WORK / "logs" / log_name, "w") as log:
        p = subprocess.Popen(cmd, cwd=CODE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if p.wait():
            raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")


class HubCheckpoints:
    """Keep a training run resumable across Kaggle sessions via the HF repo.

    - restore(): copy the run's latest checkpoint (and logs) from HF into run_dir
    - start(): mirror the newest COMPLETE checkpoint to HF every `every_s` seconds
    - finish(): final sync; on success upload the adapter and run files to
      adapters/<run_id>/ and delete the temporary checkpoints from HF
    """

    LOGS = (
        "train_log.jsonl",
        "first_batch.json",
        "first_example.json",
        "reference_logps.json",
        "validation.json",
    )

    def __init__(self, run_id: str, run_dir: Path, every_s: int = 600, keep_candidate_adapters: bool = False):
        import threading

        from huggingface_hub import HfApi

        self.api, self.run_id, self.run_dir, self.every_s = HfApi(), run_id, run_dir, every_s
        self.remote = f"checkpoints/{run_id}/latest"
        self.uploaded = None
        self.stop = threading.Event()
        self.keep_candidate_adapters = keep_candidate_adapters
        self.thread = None

    def restore(self) -> None:
        import json
        import shutil

        from huggingface_hub import snapshot_download

        if not any(f.startswith(f"checkpoints/{self.run_id}/") for f in self.api.list_repo_files(HF_REPO)):
            raise SystemExit(f"no checkpoint on HF for {self.run_id}")
        snapshot_download(HF_REPO, allow_patterns=[f"checkpoints/{self.run_id}/**"], local_dir="/tmp/restore")
        src = Path("/tmp/restore/checkpoints") / self.run_id / "latest"
        step = json.loads((src / "ckpt" / "meta.json").read_text())["step"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "ckpt", self.run_dir / f"ckpt-{step}")
        for name in self.LOGS:
            if (src / name).exists():
                shutil.copy(src / name, self.run_dir / name)
        if (src / "candidates").is_dir():
            shutil.copytree(src / "candidates", self.run_dir / "candidates", dirs_exist_ok=True)
        print(f"restored ckpt-{step} for {self.run_id} from HF", flush=True)

    def _latest(self):
        cks = [p for p in self.run_dir.glob("ckpt-*") if (p / "COMPLETE").exists()]
        return max(cks, key=lambda p: int(p.name.split("-")[1])) if cks else None

    def sync(self) -> None:
        import shutil

        ck = self._latest()
        if ck is None or ck.name == self.uploaded:
            return
        stage = Path("/tmp/ckpt_upload")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(ck, stage / "ckpt")
        if self.keep_candidate_adapters:
            saved = stage / "candidates"
            if (self.run_dir / "candidates").is_dir():
                shutil.copytree(self.run_dir / "candidates", saved)
            for candidate in self.run_dir.glob("ckpt-*"):
                if (candidate / "COMPLETE").is_file() and int(candidate.name[5:]) <= int(ck.name[5:]):
                    shutil.copytree(candidate / "adapter", saved / candidate.name, dirs_exist_ok=True)
        for name in self.LOGS:
            if (self.run_dir / name).exists():
                shutil.copy(self.run_dir / name, stage / name)
        self.api.upload_folder(
            repo_id=HF_REPO,
            folder_path=str(stage),
            path_in_repo=self.remote,
            delete_patterns=["*"],
            commit_message=f"Checkpoint {self.run_id} {ck.name} (temporary, for resume)",
        )
        self.uploaded = ck.name
        print(f"synced {ck.name} to HF", flush=True)

    def start(self) -> None:
        import threading

        def loop():
            while not self.stop.wait(self.every_s):
                try:
                    self.sync()
                except Exception as e:  # noqa: BLE001 - a failed sync must not kill training; the next one retries
                    print("checkpoint sync failed:", type(e).__name__, e, flush=True)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop_sync(self) -> None:
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.sync()

    def finish(self, code_commit: str, keep_checkpoints: bool = False) -> dict:
        import json
        import shutil

        self.stop_sync()
        info = json.loads((self.run_dir / "run.json").read_text())
        info["runner"] = "kaggle"
        (self.run_dir / "run.json").write_text(json.dumps(info, indent=2))
        if info.get("status") == "complete":
            stage = Path("/tmp/adapter_upload")
            shutil.rmtree(stage, ignore_errors=True)
            shutil.copytree(self.run_dir / "adapter", stage / "adapter")
            for name in ("run.json", *self.LOGS):
                if (self.run_dir / name).exists():
                    shutil.copy(self.run_dir / name, stage / name)
            files = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
            print("uploading adapter files:", files)
            self.api.upload_folder(
                repo_id=HF_REPO,
                folder_path=str(stage),
                path_in_repo=f"adapters/{self.run_id}",
                commit_message=f"Add LoRA adapter {self.run_id} (code {code_commit[:7]}, Kaggle T4)",
            )
            if not keep_checkpoints:
                self.api.delete_folder(
                    path_in_repo=f"checkpoints/{self.run_id}",
                    repo_id=HF_REPO,
                    commit_message=f"Remove temporary checkpoints for completed run {self.run_id}",
                )
        return info
