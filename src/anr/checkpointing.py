"""Training checkpoints with exact resume: RNG states, completion markers, retention."""

from __future__ import annotations

import json
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> list[str]:
    """Restore RNG states; returns descriptions of any state that could not be restored."""
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    missing = []
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    elif "cuda" in s:
        missing.append("cuda rng (checkpoint from a CUDA run, resuming without CUDA)")
    return missing


def latest_complete(run_dir: Path) -> Path | None:
    ckpts = sorted(
        (p for p in run_dir.glob("ckpt-*") if (p / "COMPLETE").exists()),
        key=lambda p: int(p.name.split("-")[1]),
    )
    return ckpts[-1] if ckpts else None


def save_checkpoint(run_dir: Path, step: int, model, training_state: dict, meta: dict, keep: int = 2) -> Path:
    """Write adapter + state, then the COMPLETE marker last; keep only the newest `keep` checkpoints."""
    ck = run_dir / f"ckpt-{step}"
    if ck.exists():
        shutil.rmtree(ck)
    model.save_pretrained(ck / "adapter")
    (ck / "adapter" / "README.md").unlink(missing_ok=True)  # PEFT's placeholder model card
    torch.save({**training_state, "rng": rng_state(), "step": step}, ck / "state.pt")
    (ck / "meta.json").write_text(json.dumps({**meta, "step": step}))
    (ck / "COMPLETE").write_text(datetime.now(UTC).isoformat())
    for old in sorted(run_dir.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))[:-keep]:
        shutil.rmtree(old)
    return ck


def load_checkpoint(ck: Path, model, device: str, expect_meta: dict) -> dict:
    """Load adapter weights and training state after checking config/data digests match."""
    meta = json.loads((ck / "meta.json").read_text())
    for k, v in expect_meta.items():
        if meta.get(k) != v:
            raise SystemExit(f"refusing to resume {ck}: {k} differs ({meta.get(k)} != {v})")
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(ck / "adapter" / "adapter_model.safetensors", device=device))
    return torch.load(ck / "state.pt", map_location="cpu", weights_only=False)  # RNG states must stay on CPU
