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
        roots = [Path(p).parents[2] for p in glob.glob("/kaggle/input/**/src/anr/__init__.py", recursive=True)]
        if len(roots) != 1:
            raise SystemExit(f"expected one code bundle under /kaggle/input, found {roots}")
        shutil.copytree(roots[0], CODE_DIR, dirs_exist_ok=True)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    if len(commits) != 1:
        raise SystemExit(f"expected one COMMIT file, found {commits}")
    sha = Path(commits[0]).read_text().strip()
    expected = globals().get("EXPECTED_COMMIT")
    if expected and sha != expected:
        raise SystemExit(f"attached code bundle is {sha[:7]}, expected {expected[:7]}: Kaggle served an older "
                         "dataset version; re-run after it updates")
    if extra_pip:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *extra_pip], check=True)
    os.environ["PYTHONPATH"] = str(CODE_DIR / "src")
    sys.path.insert(0, str(CODE_DIR / "src"))
    print(f"code commit {sha}", flush=True)
    return sha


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
