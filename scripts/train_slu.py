"""LoRA fine-tuning of a small instruction model as the intent/slot extractor, with exact resume.

Usage:
  python scripts/train_slu.py --config configs/train_slu.yaml --data artifacts/slu/data --out artifacts/runs
  python scripts/train_slu.py ... --run-id <id>              # resume
  python scripts/train_slu.py ... --stop-after-steps 10      # interruption test

Input: <data>/train.jsonl from scripts/build_slu_data.py. Each example is the model's chat
template applied to the prompt (system + transcript), followed by the JSON answer and the
end-of-turn token; only the answer tokens are supervised.
Outputs in <out>/<run id>/: run.json, train_log.jsonl, first_example.json (decoded first example,
to check masking), checkpoints ckpt-<step>/ (anr.checkpointing: exact resume, digest-checked)
and the final adapter in adapter/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import transformers
import yaml

from anr.checkpointing import latest_complete, load_checkpoint, save_checkpoint, set_rng_state
from anr.mixing import derive_seed

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

IGNORE = -100  # label value ignored by the loss


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def encode(tok: PreTrainedTokenizerBase, ex: dict, max_len: int) -> tuple[list[int], list[int]]:
    """(input_ids, labels) with labels = -100 on every prompt token."""
    prompt = tok.apply_chat_template(ex["messages"], add_generation_prompt=True, tokenize=False)
    answer = ex["target"] + tok.eos_token
    # Prompt and answer are tokenised separately so the supervised span starts exactly at the answer.
    prompt_ids = tok(prompt, add_special_tokens=False).input_ids
    answer_ids = tok(answer, add_special_tokens=False).input_ids
    ids = prompt_ids + answer_ids
    if len(ids) > max_len:
        raise ValueError(f"example {ex['id']} has {len(ids)} tokens > max_len {max_len}")
    return ids, [IGNORE] * len(prompt_ids) + answer_ids


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    """Right-pad (input_ids, labels) pairs into tensors with an attention mask."""
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA fine-tuning of the intent/slot extractor.")
    ap.add_argument("--config", required=True, help="training config YAML, e.g. configs/train_slu.yaml")
    ap.add_argument("--data", required=True, help="dir with train.jsonl from scripts/build_slu_data.py")
    ap.add_argument("--out", default="artifacts/runs", help="parent directory for the run directory")
    ap.add_argument("--run-id", help="use this exact run id; resumes from its latest complete checkpoint")
    ap.add_argument("--stop-after-steps", type=int, help="exit after this global step (interruption test)")
    ap.add_argument("--code-commit", default="unknown", help="code version recorded in run.json")
    args = ap.parse_args()

    cfg_bytes = Path(args.config).read_bytes()
    cfg = yaml.safe_load(cfg_bytes)
    tc, seed = cfg["train"], cfg["seed"]
    train_path = Path(args.data) / "train.jsonl"
    data_sha = sha16(train_path.read_bytes())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_id = args.run_id or datetime.now(UTC).strftime(f"{cfg['run_name']}-%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
    amp_dtype = torch.float16 if cuda else None  # T4: FP16 autocast + GradScaler (no BF16)

    # Imported here so that --help does not pay for loading them.
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["model_revision"])
    base_dtype = getattr(torch, tc.get("base_dtype", "float32")) if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["model_revision"], dtype=base_dtype
    )
    lc = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lc["r"],
            lora_alpha=lc["alpha"],
            lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    if tc.get("gradient_checkpointing"):
        # Non-reentrant checkpointing lets gradients reach LoRA weights even though base weights are frozen.
        model.base_model.model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device).train()
    lora_modules = sorted({n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n})
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    examples = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    if tc.get("limit"):  # seeded subset for smoke tests
        examples = sorted(examples, key=lambda e: derive_seed(seed, "slu-limit", e["id"]))[: tc["limit"]]
    encoded = {e["id"]: encode(tok, e, tc["max_len"]) for e in examples}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    bs, accum = tc["batch_size"], tc["grad_accum"]
    batches_per_epoch = -(-len(examples) // bs)  # ceiling division: the last batch may be short
    total_steps = (batches_per_epoch * tc["epochs"]) // accum
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    sched = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is not None)
    # Digests checked on resume: a checkpoint is only resumed with the same config and data.
    meta = {"config_sha": sha16(cfg_bytes), "data_sha": data_sha}

    step, start_epoch, start_batch, resumed_from, not_restored = 0, 0, 0, None, []
    ck = latest_complete(run_dir)
    if ck is not None:
        state = load_checkpoint(ck, model, device, meta)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        not_restored = set_rng_state(state["rng"])
        step, start_epoch, start_batch = state["step"], state["epoch"], state["next_batch"]
        resumed_from = ck.name
        print(
            f"resumed from {ck.name}: step {step}, lr {sched.get_last_lr()[0]:.3e}, "
            f"not restored: {not_restored or 'none'}",
            flush=True,
        )

    first = examples[0]
    first_ids, first_labels = encoded[first["id"]]
    (run_dir / "first_example.json").write_text(
        json.dumps(
            {
                "id": first["id"],
                "full_text": tok.decode(first_ids),
                "supervised_text": tok.decode([t for t in first_labels if t != IGNORE]),
                "n_tokens": len(first_ids),
                "n_supervised": sum(t != IGNORE for t in first_labels),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    run = {
        "run_id": run_id,
        "stage": "train_slu_lora",
        "status": "running",
        "model": cfg["model"],
        "model_revision": cfg["model_revision"],
        "config": cfg,
        "config_sha16": meta["config_sha"],
        "data_sha16": data_sha,
        "code_commit": args.code_commit,
        "device": device,
        "precision": "fp16 autocast + GradScaler" if amp_dtype else "fp32",
        "base_weights_dtype": str(base_dtype),
        "trainable_params": trainable,
        "total_params": total,
        "lora_modules_resolved": len(lora_modules),
        "n_examples": len(examples),
        "max_tokens": max(len(ids) for ids, _ in encoded.values()),
        "optimizer_steps_total": total_steps,
        "resumed_from": resumed_from,
        "state_not_restored": not_restored,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "started_at": datetime.now(UTC).isoformat(),
    }
    if cuda:
        run["device_name"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    print(f"trainable {trainable:,} / {total:,}; {len(examples)} examples; {total_steps} steps", flush=True)

    def save(next_epoch: int, next_batch: int) -> None:
        training_state = {
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": next_epoch,
            "next_batch": next_batch,
        }
        save_checkpoint(run_dir, step, model, training_state, meta)

    # Batches of similar length (less padding); the batch order is shuffled per epoch below.
    by_length = sorted(examples, key=lambda e: (len(encoded[e["id"]][0]), e["id"]))
    length_batches = [by_length[i : i + bs] for i in range(0, len(by_length), bs)]

    t0, seen, micro = time.time(), 0, 0
    with (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for epoch in range(start_epoch, tc["epochs"]):
            # Batch order depends only on (seed, epoch), so a resumed run can skip to `start_batch`.
            perm = np.random.default_rng(derive_seed(seed, "slu-batches", str(epoch))).permutation(
                len(length_batches)
            )
            batches = [length_batches[i] for i in perm]
            for b_idx in range(start_batch if epoch == start_epoch else 0, len(batches)):
                batch = batches[b_idx]
                inputs = {
                    k: v.to(device) for k, v in collate([encoded[e["id"]] for e in batch], pad_id).items()
                }
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = model(**inputs).loss / accum
                scaler.scale(loss).backward()
                micro += 1
                seen += len(batch)
                if micro % accum:
                    continue

                scaler.unscale_(opt)  # so gradient clipping sees true gradient norms
                gnorm = torch.nn.utils.clip_grad_norm_(params, tc["max_grad_norm"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % tc["log_every_steps"] == 0 or step == total_steps:
                    rec = {
                        "step": step,
                        "epoch": epoch,
                        "loss": round(loss.item() * accum, 4),  # loss of the last micro-batch
                        "lr": sched.get_last_lr()[0],
                        "grad_norm": round(float(gnorm), 4),
                        "examples_per_s": round(seen / (time.time() - t0), 2),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
                    }
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(rec, flush=True)
                if step % tc["save_every_steps"] == 0:
                    save(epoch, b_idx + 1)
                if args.stop_after_steps and step >= args.stop_after_steps:
                    save(epoch, b_idx + 1)
                    print(f"stopping after step {step} (interruption test)", flush=True)
                    return
            start_batch = 0

    save(tc["epochs"], 0)
    model.save_pretrained(run_dir / "adapter")
    (run_dir / "adapter" / "README.md").unlink(missing_ok=True)  # PEFT's placeholder model card
    run.update(
        status="complete",
        finished_at=datetime.now(UTC).isoformat(),
        optimizer_steps=step,
        wall_seconds_this_session=round(time.time() - t0, 1),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
    )
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    print("done", run_id, flush=True)


if __name__ == "__main__":
    main()
