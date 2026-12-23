"""DPO on the Whisper LoRA adapter: prefer silence on noise-only audio, correct text over
invented text on speech, and speech over silence when someone is talking.

Usage:
  python scripts/train_dpo.py --config configs/train_dpo_v2.yaml --data-root <dir with data/> \\
      --pairs data/dpo/pairs.jsonl --sft-adapter <adapter dir> --out artifacts/runs [--run-id ID]

Inputs: pairs from scripts/build_dpo_pairs.py (each stores an audio recipe, which is rebuilt
here from the packed audio under <data-root>/data/audio) and the SFT adapter.
Outputs in <out>/<run id>/: run.json, train_log.jsonl, reference_logps.json, checkpoints
ckpt-<step>/ (anr.checkpointing: exact resume, digest-checked) and the final adapter in adapter/.

Method:
- The policy starts from the SFT adapter; the reference is the same SFT adapter, frozen. At
  step 0 they are identical, so reference log-probabilities are computed once in a first pass
  (LoRA dropout disabled) and stored in the run directory; that file is part of resume state.
- For each pair the encoder runs once on the audio; the decoder scores chosen and rejected.
  A sequence log-probability is the sum over supervised tokens (transcript and <|endoftext|>;
  the language/task prompt is never scored), so an empty transcript scores only <|endoftext|>.
- Loss = -log sigmoid(beta * ((pc - rc) - (pr - rr)))  +  sft_weight * mean token NLL(chosen),
  where p* are policy and r* reference log-probabilities of chosen (c) and rejected (r).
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

import numpy as np
import torch
import transformers
import yaml

from anr.asr_config import MODEL, MODEL_REVISION
from anr.checkpointing import latest_complete, load_checkpoint, save_checkpoint, set_rng_state
from anr.data.pack import PackedStore
from anr.mixing import derive_seed, mix_at_snr
from anr.train_data import IGNORE, collate, encode_labels


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def seq_logps(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum and count of log-probabilities of the supervised label tokens, per sequence."""
    mask = labels != IGNORE
    logp = torch.log_softmax(logits.float(), dim=-1)
    # clamp: masked positions hold -100, which is not a valid index; their values are zeroed by the mask.
    token_logp = logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
    return token_logp.sum(-1), mask.sum(-1)


def cap_noise_pairs(pairs: list[dict], limit: int, seed: int) -> list[dict]:
    """Keep a seeded subset of `limit` noise_silence pairs (all other pairs kept, order unchanged)."""
    noise = sorted(
        (p for p in pairs if p["type"] == "noise_silence"),
        key=lambda p: (derive_seed(seed, "dpo-noise-pair", p["pair_id"]), p["pair_id"]),
    )
    kept = {p["pair_id"] for p in noise[:limit]}
    return [p for p in pairs if p["type"] != "noise_silence" or p["pair_id"] in kept]


def main() -> None:
    ap = argparse.ArgumentParser(description="DPO on a Whisper LoRA adapter with a frozen reference.")
    ap.add_argument("--config", required=True, help="training config YAML, e.g. configs/train_dpo_v2.yaml")
    ap.add_argument("--data-root", required=True, help="directory containing data/audio")
    ap.add_argument("--pairs", required=True, help="pairs JSONL from scripts/build_dpo_pairs.py")
    ap.add_argument("--sft-adapter", required=True, help="SFT adapter dir: policy init and frozen reference")
    ap.add_argument("--out", default="artifacts/runs", help="parent directory for the run directory")
    ap.add_argument("--run-id", help="use this exact run id; resumes from its latest complete checkpoint")
    ap.add_argument("--stop-after-steps", type=int, help="exit after this global step (interruption test)")
    ap.add_argument("--code-commit", default="unknown", help="code version recorded in run.json")
    args = ap.parse_args()

    cfg_bytes = Path(args.config).read_bytes()
    cfg = yaml.safe_load(cfg_bytes)
    tc, seed = cfg["train"], cfg["seed"]
    pairs_path = Path(args.pairs)
    pairs = read_jsonl(pairs_path)
    noise_limit = cfg["dpo"].get("max_noise_pairs")
    if noise_limit is not None:
        pairs = cap_noise_pairs(pairs, noise_limit, seed)
    if tc.get("limit"):
        pairs = pairs[: tc["limit"]]
    # Digests checked on resume: a checkpoint is only resumed with the same config, pairs and SFT adapter.
    meta = {
        "config_sha": sha16(cfg_bytes),
        "pairs_sha": sha16(pairs_path.read_bytes()),
        "sft_adapter_sha": sha16((Path(args.sft_adapter) / "adapter_model.safetensors").read_bytes()),
    }
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_id = args.run_id or datetime.now(UTC).strftime(f"{cfg['run_name']}-%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
    amp_dtype = torch.float16 if cuda else None  # T4: FP16 autocast + GradScaler (no BF16)
    model_id = cfg.get("model", MODEL)
    revision = cfg.get("model_revision", MODEL_REVISION if model_id == MODEL else None)

    # Imported here so that --help does not pay for loading them.
    from peft import PeftModel
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, get_linear_schedule_with_warmup

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    tok, fe = processor.tokenizer, processor.feature_extractor
    base_dtype = getattr(torch, tc.get("base_dtype", "float32")) if cuda else torch.float32
    base = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, revision=revision, dtype=base_dtype)
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    for m in model.modules():  # no LoRA dropout: policy and reference must score identically at step 0
        if hasattr(m, "lora_dropout"):
            for k in list(m.lora_dropout.keys()):
                m.lora_dropout[k] = torch.nn.Identity()
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA weights train in fp32
    if tc.get("gradient_checkpointing"):
        # Non-reentrant checkpointing lets gradients reach LoRA weights even though base weights are frozen.
        model.base_model.model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        model.base_model.model.config.use_cache = False
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)

    store = PackedStore(Path(args.data_root) / "data/audio")
    labels = {
        p["pair_id"]: (
            encode_labels(tok, p["chosen"], p["lang"]),
            encode_labels(tok, p["rejected"], p["lang"]),
        )
        for p in pairs
    }

    def audio_features(batch: list[dict]) -> np.ndarray:
        """Rebuild each pair's audio from its recipe and return log-mel features."""
        speech_ids = [p["audio"]["utt_id"] for p in batch if p["audio"]["kind"] == "speech"]
        noise_ids = {p["audio"]["noise_id"] for p in batch if p["audio"].get("noise_id")}
        speech = store.load_many(speech_ids) if speech_ids else {}
        noise = store.load_noise_many(sorted(noise_ids)) if noise_ids else {}
        audios = []
        for p in batch:
            a = p["audio"]
            if a["kind"] == "noise":
                audios.append(noise[a["noise_id"]])
            elif a["snr_db"] is None:
                audios.append(speech[a["utt_id"]])
            else:
                audios.append(
                    mix_at_snr(
                        speech[a["utt_id"]], noise[a["noise_id"]], a["snr_db"], a["seed"], a["offset"]
                    )[0]
                )
        return fe(audios, sampling_rate=16000, return_tensors="np").input_features

    def forward(batch: list[dict]) -> dict:
        """Policy log-probs (sum and token count) for chosen and rejected; encoder run once per audio."""
        feats_np = audio_features(batch)
        feats = torch.from_numpy(feats_np).to(device, base_dtype)
        # collate() also stacks features; only its decoder inputs and labels are used here.
        chosen = collate(list(feats_np), [labels[p["pair_id"]][0] for p in batch], tok.pad_token_id)
        rejected = collate(list(feats_np), [labels[p["pair_id"]][1] for p in batch], tok.pad_token_id)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            enc = model.base_model.model.model.encoder(feats).last_hidden_state
            res = {}
            for name, b in (("chosen", chosen), ("rejected", rejected)):
                out = model(encoder_outputs=(enc,), decoder_input_ids=b["decoder_input_ids"].to(device))
                s, n = seq_logps(out.logits, b["labels"].to(device))
                res[name], res[f"{name}_n"] = s, n
        return res

    bs, accum = tc["batch_size"], tc["grad_accum"]
    batches = [pairs[i : i + bs] for i in range(0, len(pairs), bs)]

    # Reference log-probs: computed once with the untrained policy (= the frozen SFT adapter) and
    # reused on resume. Written atomically so an interrupted pass is simply redone.
    ref_path = run_dir / "reference_logps.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
    if ref is None or set(ref) != set(labels):
        ref, t_ref = {}, time.time()
        with torch.no_grad():
            for b in batches:
                r = forward(b)
                for i, p in enumerate(b):
                    ref[p["pair_id"]] = [float(r["chosen"][i]), float(r["rejected"][i])]
        tmp = ref_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ref), encoding="utf-8")
        tmp.replace(ref_path)
        print(f"reference log-probs for {len(ref)} pairs in {time.time() - t_ref:.0f}s", flush=True)

    total_steps = (len(batches) * tc["epochs"]) // accum
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, tc["warmup_steps"], total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is not None)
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
        print(f"resumed from {ck.name}: step {step}, lr {sched.get_last_lr()[0]:.3e}", flush=True)

    run = {
        "run_id": run_id,
        "stage": "train_dpo",
        "status": "running",
        "model": model_id,
        "model_revision": revision,
        "sft_adapter": args.sft_adapter,
        "config": cfg,
        **{f"{k}16": v for k, v in meta.items()},
        "code_commit": args.code_commit,
        "device": device,
        "trainable_params": trainable,
        "n_pairs": len(pairs),
        "pairs_by_type": {t: sum(p["type"] == t for p in pairs) for t in sorted({p["type"] for p in pairs})},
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
    print(f"trainable {trainable:,}; {len(pairs)} pairs; {total_steps} steps", flush=True)

    beta, sft_weight = cfg["dpo"]["beta"], cfg["dpo"]["sft_weight"]
    keep_checkpoints = tc.get("keep_local_checkpoints", 2)

    def save(next_epoch: int, next_batch: int) -> None:
        training_state = {
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": next_epoch,
            "next_batch": next_batch,
        }
        save_checkpoint(run_dir, step, model, training_state, meta, keep=keep_checkpoints)

    def empty_stats() -> dict:
        return {"loss": 0.0, "dpo": 0.0, "acc": 0.0, "margin": 0.0, "n": 0}

    t0, micro, stats = time.time(), 0, empty_stats()  # stats: sums over micro-batches since the last log
    with (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for epoch in range(start_epoch, tc["epochs"]):
            # Batch order depends only on (seed, epoch), so a resumed run can skip to `start_batch`.
            order = np.random.default_rng(derive_seed(seed, "dpo-batches", str(epoch))).permutation(
                len(batches)
            )
            for b_pos in range(start_batch if epoch == start_epoch else 0, len(order)):
                b = batches[order[b_pos]]
                r = forward(b)
                ref_chosen = torch.tensor([ref[p["pair_id"]][0] for p in b], device=device)
                ref_rejected = torch.tensor([ref[p["pair_id"]][1] for p in b], device=device)
                margin = (r["chosen"] - ref_chosen) - (r["rejected"] - ref_rejected)
                dpo = -torch.nn.functional.logsigmoid(beta * margin).mean()
                nll = -(r["chosen"] / r["chosen_n"].clamp(min=1)).mean()  # mean token NLL of chosen
                loss = dpo + sft_weight * nll
                scaler.scale(loss / accum).backward()
                micro += 1
                stats["loss"] += loss.item()
                stats["dpo"] += dpo.item()
                stats["acc"] += (margin > 0).float().mean().item()
                stats["margin"] += margin.mean().item()
                stats["n"] += 1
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
                    n = stats["n"]
                    rec = {
                        "step": step,
                        "epoch": epoch,
                        "loss": round(stats["loss"] / n, 4),
                        "dpo_loss": round(stats["dpo"] / n, 4),
                        "pref_acc": round(stats["acc"] / n, 3),
                        "margin": round(stats["margin"] / n, 3),
                        "lr": sched.get_last_lr()[0],
                        "grad_norm": round(float(gnorm), 3),
                        "elapsed_s": round(time.time() - t0, 1),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
                    }
                    stats = empty_stats()
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(rec, flush=True)
                if step % tc["save_every_steps"] == 0:
                    save(epoch, b_pos + 1)
                if args.stop_after_steps and step >= args.stop_after_steps:
                    save(epoch, b_pos + 1)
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
