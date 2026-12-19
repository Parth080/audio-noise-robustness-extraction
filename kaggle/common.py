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
    """Unpack the committed code bundle and install extra packages. Returns the commit sha."""
    bundle = glob.glob("/kaggle/input/**/code.tar.gz", recursive=True)
    if not bundle:
        raise SystemExit("code.tar.gz not found: attach the anr-code dataset")
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle[0]) as tf:
        tf.extractall(CODE_DIR, filter="data")
    sha = Path(bundle[0]).with_name("COMMIT").read_text().strip()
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
