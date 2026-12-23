"""Training checkpoints with exact resume: RNG states, completion markers, retention.

Layout of `run_dir/ckpt-<step>/`:
    adapter/      PEFT adapter (save_pretrained output)
    state.pt      optimizer/scheduler/loop state plus all RNG states
    meta.json     config and data digests; resuming refuses on any mismatch
    COMPLETE      written last, so a directory without it is a partial save and is ignored

Used by scripts/train_dpo.py and scripts/train_slu.py.
"""

from __future__ import annotations

import json
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


def _step(ckpt_dir: Path) -> int:
    return int(ckpt_dir.name.split("-")[1])


def rng_state() -> dict:
    """Python, NumPy, torch CPU and (if available) CUDA RNG states."""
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
    """Newest checkpoint directory that has its COMPLETE marker, or None."""
    ckpts = sorted((p for p in run_dir.glob("ckpt-*") if (p / "COMPLETE").exists()), key=_step)
    return ckpts[-1] if ckpts else None


def save_checkpoint(run_dir: Path, step: int, model, training_state: dict, meta: dict, keep: int = 2) -> Path:
    """Write adapter + state, then the COMPLETE marker last; keep only the newest `keep` checkpoints.

    The checkpoint just written is never deleted, even if partial saves with higher step
    numbers are left over from an earlier crashed run.
    """
    ck = run_dir / f"ckpt-{step}"
    if ck.exists():
        shutil.rmtree(ck)
    model.save_pretrained(ck / "adapter")
    (ck / "adapter" / "README.md").unlink(missing_ok=True)  # PEFT's placeholder model card
    torch.save({**training_state, "rng": rng_state(), "step": step}, ck / "state.pt")
    (ck / "meta.json").write_text(json.dumps({**meta, "step": step}), encoding="utf-8")
    (ck / "COMPLETE").write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
    for old in sorted(run_dir.glob("ckpt-*"), key=_step)[:-keep]:
        if old != ck:
            shutil.rmtree(old)
    return ck


def load_checkpoint(ck: Path, model, device: str, expect_meta: dict) -> dict:
    """Load adapter weights and training state after checking config/data digests match."""
    meta = json.loads((ck / "meta.json").read_text(encoding="utf-8"))
    for k, v in expect_meta.items():
        if meta.get(k) != v:
            raise SystemExit(f"refusing to resume {ck}: {k} differs ({meta.get(k)} != {v})")
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(ck / "adapter" / "adapter_model.safetensors", device=device))
    # map_location="cpu": torch.set_rng_state needs CPU tensors. weights_only=False: the state
    # holds Python and NumPy RNG tuples; only load checkpoints this code wrote.
    return torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
