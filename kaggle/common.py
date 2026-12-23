"""Helpers shared by the Kaggle notebook scripts.

How the Kaggle runners work
---------------------------
Each folder kaggle/<name>/ holds one notebook script (<name>.py) and, for most, a config.json with its
run settings. `kaggle/push_kernel.sh <name> [gpu]` pushes them as a private Kaggle script kernel whose
source is, in order: `EXPECTED_COMMIT = "<git HEAD sha>"`, this file, then <name>.py. That is why the
notebook scripts use names such as `run` and `HF_REPO` without importing them.

At run time a notebook:
  1. loads an HF write token from `hf.env` in the private Kaggle dataset `<user>/hf-token`
     (load_hf_token; the token is never printed);
  2. unpacks the code bundle from the private dataset `<user>/anr-code` into CODE_DIR and refuses to run
     unless its COMMIT matches EXPECTED_COMMIT (setup_code). `kaggle/push_code.sh` uploads that bundle as a
     `git archive` of HEAD, so a notebook always runs one exact, committed version of the code;
  3. downloads data (manifests, packed audio, transcripts, adapters) from the Hugging Face repo HF_REPO,
     because GitHub holds code only;
  4. runs the project's scripts as subprocesses (run), logging to /kaggle/working/logs;
  5. uploads results to HF: runs/<run_id>/ for evaluations, adapters/<run_id>/ for training.

Kaggle sessions are capped at 12 hours, so training is resumable across sessions (HubCheckpoints): the
newest complete checkpoint is mirrored to HF checkpoints/<run_id>/latest every 10 minutes, and a new
session started with that run_id in config.json restores it first.

Private resources needed: a Kaggle account (KAGGLE_USER for the push scripts), the `<user>/hf-token`
dataset containing hf.env with HF_TOKEN=<token with write access to HF_REPO>, and internet access in the
kernel. To use your own HF repo instead of the default, set ANR_HF_REPO=<owner>/<repo> when running
push_kernel.sh; the repo must already hold the data the notebook downloads (see prep_data).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

CODE_DIR = Path("/tmp/anr")
WORK = Path("/kaggle/working")
INPUT = "/kaggle/input"
# Hugging Face repo for data, checkpoints, adapters and results. Override with ANR_HF_REPO: from the
# environment, or as a global that push_kernel.sh bakes into the kernel when ANR_HF_REPO is set at push time.
HF_REPO = (
    os.environ.get("ANR_HF_REPO")
    or globals().get("ANR_HF_REPO")
    or "Parth0124/audio-noise-robustness-extraction"
)
# Library versions the GPU stages were run with (Kaggle's preinstalled versions drift).
PINNED_MODEL_LIBS = ["transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0"]


def find_inputs(pattern: str) -> list[str]:
    """Paths under /kaggle/input matching `pattern` at any depth.

    glob.glob follows symlinked directories (attached datasets may be mounted that way); Path.rglob
    before Python 3.13 does not.
    """
    return glob.glob(f"{INPUT}/**/{pattern}", recursive=True)  # noqa: PTH207


def load_config(name: str) -> dict:
    """The notebook's kaggle/<name>/config.json from the code bundle."""
    return json.loads((CODE_DIR / "kaggle" / name / "config.json").read_text(encoding="utf-8"))


def load_hf_token() -> None:
    """Put the HF token from the attached private `hf-token` dataset into HF_TOKEN. Never printed."""
    paths = find_inputs("hf.env")
    if not paths:
        raise SystemExit("hf.env not found: attach the private hf-token dataset")
    values = {}
    # Accept `KEY=value`, `export KEY=value` and quoted values; utf-8-sig drops a BOM from Windows editors.
    for line in Path(paths[0]).read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep:
            values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    token = values.get("HF_TOKEN") or values.get("HF_API_TOKEN")
    if not token:
        raise SystemExit(f"no HF_TOKEN/HF_API_TOKEN in hf.env (keys: {sorted(values)})")
    os.environ["HF_TOKEN"] = token


def setup_code(extra_pip: list[str]) -> str:
    """Copy the attached code bundle into CODE_DIR, pip-install `extra_pip`, and return the commit sha.

    Kaggle may auto-extract the uploaded code.tar.gz, so accept either the archive or its contents.
    """
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    bundle = find_inputs("code.tar.gz")
    if bundle:
        with tarfile.open(bundle[0]) as tf:
            tf.extractall(CODE_DIR, filter="data")
    else:
        roots = [Path(p).parents[2] for p in find_inputs("src/anr/__init__.py")]
        if len(roots) != 1:
            raise SystemExit(f"expected one code bundle under {INPUT}, found {roots}")
        shutil.copytree(roots[0], CODE_DIR, dirs_exist_ok=True)
    commits = find_inputs("COMMIT")
    if len(commits) != 1:
        raise SystemExit(f"expected one COMMIT file, found {commits}")
    sha = Path(commits[0]).read_text(encoding="utf-8").strip()
    # Set by push_kernel.sh; absent when this file is used on its own.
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
    """Run a project command from CODE_DIR, streaming its output and copying it to /kaggle/working/logs."""
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    with (
        (WORK / "logs" / log_name).open("w", encoding="utf-8") as log,
        subprocess.Popen(
            cmd,
            cwd=CODE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc,
    ):
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if proc.wait():
            raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")


def _ckpt_step(path: Path) -> int:
    """Training step of a `ckpt-<step>` directory."""
    return int(path.name.removeprefix("ckpt-"))


class HubCheckpoints:
    """Keep a training run resumable across Kaggle sessions via the HF repo.

    A checkpoint directory `ckpt-<step>` counts only once the trainer has written its COMPLETE marker,
    so a sync never uploads a half-written checkpoint.

    - restore(): copy the run's latest checkpoint (and logs) from HF into run_dir
    - start(): mirror the newest complete checkpoint to HF every `every_s` seconds in a background thread
    - stop_sync(): stop the thread and do a final sync
    - finish(): stop_sync(); if run.json says the run completed, upload the adapter and run files to
      adapters/<run_id>/ and delete the temporary checkpoints from HF
    """

    # Run files kept next to the checkpoint so a resumed run continues its logs and cached values.
    LOGS = (
        "train_log.jsonl",
        "first_batch.json",
        "first_example.json",
        "reference_logps.json",
        "validation.json",
    )

    def __init__(self, run_id: str, run_dir: Path, every_s: int = 600, keep_candidate_adapters: bool = False):
        """With `keep_candidate_adapters`, also mirror every complete checkpoint's adapter, so that
        DPO checkpoint selection can compare them after a resume."""
        from huggingface_hub import HfApi

        self.api, self.run_id, self.run_dir, self.every_s = HfApi(), run_id, run_dir, every_s
        self.remote = f"checkpoints/{run_id}/latest"
        self.keep_candidate_adapters = keep_candidate_adapters
        self._uploaded: str | None = None  # name of the checkpoint last mirrored to HF
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def restore(self) -> None:
        from huggingface_hub import snapshot_download

        if not any(f.startswith(f"checkpoints/{self.run_id}/") for f in self.api.list_repo_files(HF_REPO)):
            raise SystemExit(f"no checkpoint on HF for {self.run_id}")
        snapshot_download(HF_REPO, allow_patterns=[f"checkpoints/{self.run_id}/**"], local_dir="/tmp/restore")
        src = Path("/tmp/restore/checkpoints") / self.run_id / "latest"
        step = json.loads((src / "ckpt" / "meta.json").read_text(encoding="utf-8"))["step"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "ckpt", self.run_dir / f"ckpt-{step}")
        for name in self.LOGS:
            if (src / name).exists():
                shutil.copy(src / name, self.run_dir / name)
        if (src / "candidates").is_dir():
            shutil.copytree(src / "candidates", self.run_dir / "candidates", dirs_exist_ok=True)
        print(f"restored ckpt-{step} for {self.run_id} from HF", flush=True)

    def _latest(self) -> Path | None:
        complete = [p for p in self.run_dir.glob("ckpt-*") if (p / "COMPLETE").exists()]
        return max(complete, key=_ckpt_step) if complete else None

    def sync(self) -> None:
        """Upload the newest complete checkpoint, replacing the previous one on HF; no-op if unchanged."""
        ck = self._latest()
        if ck is None or ck.name == self._uploaded:
            return
        stage = Path("/tmp/ckpt_upload")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(ck, stage / "ckpt")
        if self.keep_candidate_adapters:
            # Candidates restored from earlier sessions, plus every complete adapter up to this step.
            saved = stage / "candidates"
            if (self.run_dir / "candidates").is_dir():
                shutil.copytree(self.run_dir / "candidates", saved)
            for candidate in self.run_dir.glob("ckpt-*"):
                if (candidate / "COMPLETE").is_file() and _ckpt_step(candidate) <= _ckpt_step(ck):
                    shutil.copytree(candidate / "adapter", saved / candidate.name, dirs_exist_ok=True)
        for name in self.LOGS:
            if (self.run_dir / name).exists():
                shutil.copy(self.run_dir / name, stage / name)
        self.api.upload_folder(
            repo_id=HF_REPO,
            folder_path=str(stage),
            path_in_repo=self.remote,
            delete_patterns=["*"],  # replace, so HF keeps only the latest checkpoint
            commit_message=f"Checkpoint {self.run_id} {ck.name} (temporary, for resume)",
        )
        self._uploaded = ck.name
        print(f"synced {ck.name} to HF", flush=True)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.every_s):
                try:
                    self.sync()
                except Exception as e:  # a failed sync must not kill training; the next one retries
                    print("checkpoint sync failed:", type(e).__name__, e, flush=True)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop_sync(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.sync()

    def finish(self, code_commit: str, keep_checkpoints: bool = False) -> dict:
        """Final sync and adapter upload. Returns the run's run.json (with "runner" added)."""
        self.stop_sync()
        info = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        info["runner"] = "kaggle"
        (self.run_dir / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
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
