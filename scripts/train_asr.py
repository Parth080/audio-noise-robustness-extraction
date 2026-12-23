"""LoRA fine-tuning (SFT) of Whisper on a clean/noisy training mix, with exact resume.

Usage:
  python scripts/train_asr.py --config configs/train_asr.yaml --data-root <dir with data/> \\
      --out artifacts/runs
  python scripts/train_asr.py ... --run-id <existing run id>   # resume
  python scripts/train_asr.py ... --stop-after-steps 20         # simulate an interruption

Inputs: the config (see configs/train_asr.yaml), the utterance and noise manifests under
<data-root>/data/manifests and the packed audio under <data-root>/data/audio. Training clips
are selected and mixed with noise by anr.train_data (seeded per epoch and utterance).

Outputs in <out>/<run id>/: run.json (settings, counts, versions, timings), train_log.jsonl,
first_batch.json (decoded first batch, to check label masking), checkpoints ckpt-<step>/ and,
when finished, the final adapter in adapter/.

Checkpoints (every `save_every_steps`) hold the adapter, optimizer, scheduler, grad scaler,
RNG states and the position in the epoch's batch order, plus the config and manifest digests.
A COMPLETE file is written last; only complete checkpoints are resumed, and only if their
config and data digests match the current run, so an interrupted run continues exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import transformers
import yaml

from anr.asr_config import MODEL, MODEL_REVISION
from anr.checkpointing import latest_complete, load_checkpoint, rng_state, set_rng_state
from anr.data.pack import PackedStore
from anr.mixing import derive_seed
from anr.train_data import (
    IGNORE,
    MixPolicy,
    collate,
    encode_labels,
    length_buckets,
    make_example,
    select_train,
)


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def first_batch_summary(tok, batch: list[dict], draws: list[tuple], inputs: dict) -> dict:
    """Decoded view of the first example, to check what the decoder sees and what is supervised."""
    labels = inputs["labels"][0]
    return {
        "utt_id": batch[0]["utt_id"],
        "mix": list(draws[0][:2]),
        "decoder_input": tok.decode(inputs["decoder_input_ids"][0]),
        "supervised_targets": tok.decode(labels[labels != IGNORE]),
        "n_supervised": int((labels != IGNORE).sum()),
        "feature_shape": list(inputs["input_features"].shape),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA fine-tuning of Whisper on clean and noisy speech.")
    ap.add_argument("--config", required=True, help="training config YAML, e.g. configs/train_asr.yaml")
    ap.add_argument("--data-root", required=True, help="directory containing data/manifests and data/audio")
    ap.add_argument("--out", default="artifacts/runs", help="parent directory for the run directory")
    ap.add_argument("--run-id", help="use this exact run id; resumes from its latest complete checkpoint")
    ap.add_argument("--stop-after-steps", type=int, help="exit after this global step (interruption test)")
    ap.add_argument("--code-commit", default="unknown", help="code version recorded in run.json")
    args = ap.parse_args()

    cfg_bytes = Path(args.config).read_bytes()
    cfg = yaml.safe_load(cfg_bytes)
    config_sha = sha16(cfg_bytes)
    root = Path(args.data_root)
    utt_path = root / "data/manifests/utterances.jsonl"
    noise_path = root / "data/manifests/noise.jsonl"
    manifest_sha = sha16(utt_path.read_bytes() + noise_path.read_bytes())
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    run_id = args.run_id or datetime.now(UTC).strftime(f"{cfg['run_name']}-%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device, amp_dtype = "cuda", torch.float16  # T4: FP16 autocast + GradScaler (no BF16 tensor cores)
    elif torch.backends.mps.is_available():
        device, amp_dtype = "mps", None
    else:
        device, amp_dtype = "cpu", None
    model_id = cfg.get("model", MODEL)
    revision = cfg.get("model_revision", MODEL_REVISION if model_id == MODEL else None)

    # Imported here so that --help does not pay for loading them.
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, get_linear_schedule_with_warmup

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    tok, fe = processor.tokenizer, processor.feature_extractor
    tc = cfg["train"]
    # Frozen base weights may be held in fp16 to halve memory; LoRA weights are kept in fp32 by PEFT.
    base_dtype = getattr(torch, tc.get("base_dtype", "float32"))
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, revision=revision, dtype=base_dtype)
    # The language/task prompt comes from the labels (anr.train_data.encode_labels), not from forced ids.
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    lc = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lc["r"],
            lora_alpha=lc["alpha"],
            lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"],
            bias="none",
        ),
    )
    lora_modules = sorted({n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n})
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if tc.get("gradient_checkpointing"):
        # Non-reentrant checkpointing lets gradients reach LoRA weights even though base weights are frozen.
        model.base_model.model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        model.base_model.model.config.use_cache = False
    model.to(device).train()

    utts = read_jsonl(utt_path)
    train = select_train(utts, tc["sources"], seed)
    noise_ids = sorted(
        n["noise_id"] for n in read_jsonl(noise_path) if n["split"] == "train" and n["status"] == "ok"
    )
    mix = MixPolicy(cfg["mix"]["p_clean"], tuple(cfg["mix"]["snr_choices"]), cfg["mix"]["seed"])
    store = PackedStore(root / "data/audio")
    labels = {u["utt_id"]: encode_labels(tok, u["text"], u["lang"]) for u in train}

    bs, accum = tc["batch_size"], tc["grad_accum"]
    batches_per_epoch = -(-len(train) // bs)  # ceiling division: the last batch may be short
    total_steps = (batches_per_epoch * tc["epochs"]) // accum
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    sched = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is not None)

    step, start_epoch, start_batch, resumed_from, not_restored = 0, 0, 0, None, []
    ck = latest_complete(run_dir)
    if ck is not None:
        state = load_checkpoint(ck, model, device, {"config_sha": config_sha, "manifest_sha": manifest_sha})
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        not_restored = set_rng_state(state["rng"])
        step, start_epoch, start_batch = state["step"], state["epoch"], state["next_batch"]
        resumed_from = ck.name
        print(
            f"resumed from {ck.name}: step {step}, epoch {start_epoch}, next batch {start_batch}; "
            f"lr {sched.get_last_lr()[0]:.3e}; not restored: {not_restored or 'none'}",
            flush=True,
        )

    run = {
        "run_id": run_id,
        "stage": "train_asr_lora",
        "status": "running",
        "model": model_id,
        "model_revision": revision,
        "config": cfg,
        "config_sha16": config_sha,
        "manifest_sha16": manifest_sha,
        "code_commit": args.code_commit,
        "device": device,
        "precision": "fp16 autocast + GradScaler" if amp_dtype else "fp32",
        "base_weights_dtype": str(base_dtype),
        "lora_weights_dtype": str(next(p.dtype for p in model.parameters() if p.requires_grad)),
        "gradient_checkpointing": bool(tc.get("gradient_checkpointing")),
        "lora_modules_resolved": len(lora_modules),
        "lora_module_examples": lora_modules[:6],
        "trainable_params": trainable,
        "total_params": total,
        "n_train_utterances": len(train),
        "train_per_source_lang": {
            f"{s}/{lang}": sum(u["source"] == s and u["lang"] == lang for u in train)
            for s, lang in sorted({(u["source"], u["lang"]) for u in train})
        },
        "batches_per_epoch": batches_per_epoch,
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
    if device == "cuda":
        run["device_name"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    print(
        f"trainable {trainable:,} / {total:,} params; {len(lora_modules)} LoRA modules; "
        f"{len(train)} utterances; {total_steps} optimizer steps",
        flush=True,
    )

    def save_adapter(path: Path) -> None:
        model.save_pretrained(path)
        (path / "README.md").unlink(missing_ok=True)  # PEFT writes a placeholder model card; drop it

    def save(next_epoch: int, next_batch: int) -> None:
        # Same contents and retention (newest two) as anr.checkpointing.save_checkpoint, but this
        # trainer keeps its own on-disk layout: state.pt key order and run_id in meta.json.
        ck = run_dir / f"ckpt-{step}"
        if ck.exists():
            shutil.rmtree(ck)
        save_adapter(ck / "adapter")
        torch.save(
            {
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": rng_state(),
                "step": step,
                "epoch": next_epoch,
                "next_batch": next_batch,
            },
            ck / "state.pt",
        )
        (ck / "meta.json").write_text(
            json.dumps(
                {"config_sha": config_sha, "manifest_sha": manifest_sha, "step": step, "run_id": run_id}
            ),
            encoding="utf-8",
        )
        (ck / "COMPLETE").write_text(datetime.now(UTC).isoformat(), encoding="utf-8")  # written last
        for old in sorted(run_dir.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))[:-2]:
            shutil.rmtree(old)

    def prepare(epoch: int, batch: list[dict]) -> tuple[list[tuple], dict]:
        """CPU work for one batch. Deterministic and free of global RNG use, so prefetching it
        in a background thread does not change results or resume exactness."""
        draws = [mix.draw(epoch, u["utt_id"], noise_ids) for u in batch]  # (snr, noise_id, mix_seed)
        speech = store.load_many([u["utt_id"] for u in batch])
        noise = store.load_noise_many(sorted({d[1] for d in draws if d[1]}))
        audios = [
            make_example(speech[u["utt_id"]], noise.get(d[1]), d[0], d[2])
            for u, d in zip(batch, draws, strict=True)
        ]
        feats = fe(audios, sampling_rate=16000, return_tensors="np").input_features
        return draws, collate(list(feats), [labels[u["utt_id"]] for u in batch], tok.pad_token_id)

    t0, seen, micro = time.time(), 0, 0
    data_wait, compute = 0.0, 0.0
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as log,
    ):
        for epoch in range(start_epoch, tc["epochs"]):
            # Batch order depends only on (seed, epoch), so a resumed run can skip to `start_batch`.
            epoch_batches = length_buckets(
                train, bs, np.random.default_rng(derive_seed(seed, "batches", str(epoch)))
            )
            first = start_batch if epoch == start_epoch else 0
            pending = (
                pool.submit(prepare, epoch, epoch_batches[first]) if first < len(epoch_batches) else None
            )
            for b_idx in range(first, len(epoch_batches)):
                batch = epoch_batches[b_idx]
                tw = time.time()
                draws, inputs = pending.result()
                data_wait += time.time() - tw
                if b_idx + 1 < len(
                    epoch_batches
                ):  # overlap the next batch's CPU work with this step's GPU work
                    pending = pool.submit(prepare, epoch, epoch_batches[b_idx + 1])
                tc0 = time.time()
                if step == 0 and micro == 0 and resumed_from is None:
                    (run_dir / "first_batch.json").write_text(
                        json.dumps(
                            first_batch_summary(tok, batch, draws, inputs), ensure_ascii=False, indent=2
                        ),
                        encoding="utf-8",
                    )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                inputs["input_features"] = inputs["input_features"].to(base_dtype)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = model(**inputs).loss / accum
                scaler.scale(loss).backward()
                micro += 1
                seen += len(batch)
                if micro % accum:
                    compute += time.time() - tc0
                    continue

                scaler.unscale_(opt)  # so gradient clipping sees true gradient norms
                gnorm = torch.nn.utils.clip_grad_norm_(params, tc["max_grad_norm"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if device == "cuda":
                    torch.cuda.synchronize()  # so compute_s measures GPU time, not just kernel launches
                compute += time.time() - tc0
                if step % tc["log_every_steps"] == 0 or step == total_steps:
                    rec = {
                        "step": step,
                        "epoch": epoch,
                        "loss": round(loss.item() * accum, 4),  # loss of the last micro-batch
                        "lr": sched.get_last_lr()[0],
                        "grad_norm": round(float(gnorm), 4),
                        "samples_per_s": round(seen / (time.time() - t0), 2),
                        "data_wait_s": round(data_wait, 1),
                        "compute_s": round(compute, 1),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                        if device == "cuda"
                        else None,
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
    save_adapter(run_dir / "adapter")
    run.update(
        status="complete",
        finished_at=datetime.now(UTC).isoformat(),
        optimizer_steps=step,
        wall_seconds_this_session=round(time.time() - t0, 1),
        samples_this_session=seen,
        data_wait_seconds=round(data_wait, 1),
        compute_seconds=round(compute, 1),
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
    )
    (run_dir / "run.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    print("done", run_id, flush=True)


if __name__ == "__main__":
    main()
