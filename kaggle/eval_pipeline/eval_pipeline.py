# Compare all Whisper variants on one T4 with identical decoding and a frozen extractor.
import json
import time

load_hf_token()
sha = setup_code(["transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0", "soxr", "jiwer", "pyyaml"])

from huggingface_hub import HfApi, snapshot_download

api = HfApi()
extractor = "adapters/slu-qwen15-v2-20261220T213649Z/adapter"
models = {
    "original": None,
    "lora": "adapters/lora-mix-20261220T153615Z/adapter",
    "dpo-v1": "adapters/dpo-whisper-20261221T065756Z/adapter",
}
paths = [f"{path}/*" for path in (*models.values(), extractor) if path]
source_revision = api.model_info(HF_REPO).sha
data = Path(
    snapshot_download(
        HF_REPO,
        revision=source_revision,
        local_dir="/tmp/hfdata",
        allow_patterns=["data/manifests/*", "data/audio/**", *paths],
    )
)
manifest = data / "data/manifests"
audio = data / "data/audio"
outputs = Path("/tmp/comparison")


def evaluate(label, adapter, adapter_revision):
    run_id = f"pipeline-t4-{sha[:7]}-{label}"
    if api.file_exists(HF_REPO, f"runs/{run_id}/run.json"):
        print(f"{run_id} already uploaded", flush=True)
        return
    out = outputs / run_id
    out.mkdir(parents=True, exist_ok=True)
    options = ["--adapter", str(data / adapter)] if adapter else []
    run(
        [
            sys.executable,
            "scripts/eval_asr.py",
            "--grid",
            str(manifest / "grid_test.jsonl"),
            "--utterances",
            str(manifest / "utterances.jsonl"),
            "--audio",
            str(audio),
            "--out",
            str(out),
            "--run-name",
            label,
            "--run-id",
            "asr",
            "--batch-size",
            "32",
            *options,
        ],
        f"{run_id}-asr.log",
    )
    metrics = json.loads((out / "asr/metrics.json").read_text())
    if metrics["status_counts"] != {"ok": 21280}:
        raise ValueError(f"{run_id}: incomplete ASR test grid: {metrics['status_counts']}")
    noise = out / "noise.jsonl"
    run(
        [
            sys.executable,
            "scripts/transcribe_noise.py",
            "--split",
            "test",
            "--noise",
            str(manifest / "noise.jsonl"),
            "--audio",
            str(audio),
            "--out",
            str(noise),
            "--batch-size",
            "32",
            *options,
        ],
        f"{run_id}-noise.log",
    )
    run(
        [
            sys.executable,
            "scripts/eval_slu.py",
            "--adapter",
            str(data / extractor),
            "--transcripts",
            str(out / "asr"),
            "--noise",
            str(noise),
            "--utterances",
            str(manifest / "utterances.jsonl"),
            "--out",
            str(out),
            "--run-name",
            "slu",
            "--batch-size",
            "32",
        ],
        f"{run_id}-slu.log",
    )
    next(out.glob("slu-*/run.json")).parent.rename(out / "slu")
    slu_metrics = json.loads((out / "slu/metrics.json").read_text())["slices"]["all"]
    if (slu_metrics["n_intelligible"], slu_metrics["n_unintelligible"]) != (9280, 386):
        raise ValueError(f"{run_id}: unexpected speech or noise-only sample count")
    metadata = {
        "run_id": run_id,
        "status": "complete",
        "stage": "eval_pipeline",
        "model": label,
        "code_commit": sha,
        "data_revision": source_revision,
        "asr_adapter_revision": adapter_revision,
        "asr_adapter": adapter,
        "extractor_adapter": extractor,
        "asr": "asr",
        "slu": "slu",
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    api.upload_folder(
        repo_id=HF_REPO,
        folder_path=out,
        path_in_repo=f"runs/{run_id}",
        commit_message=f"Add {run_id} test results",
    )
    print(f"uploaded {run_id}", flush=True)


for label, adapter in models.items():
    evaluate(label, adapter, source_revision)

for _ in range(60):
    info = api.model_info(HF_REPO)
    validated = sorted(
        s.rfilename.removesuffix("/validation.json")
        for s in info.siblings
        if s.rfilename.startswith("adapters/dpo-v2-whisper-") and s.rfilename.endswith("/validation.json")
    )
    if validated:
        adapter = f"{validated[-1]}/adapter"
        snapshot_download(HF_REPO, revision=info.sha, local_dir=data, allow_patterns=[f"{adapter}/*"])
        evaluate("dpo-v2", adapter, info.sha)
        break
    print("Waiting for validation-selected DPO v2 adapter on Hugging Face", flush=True)
    time.sleep(60)
else:
    raise SystemExit("DPO v2 adapter was not ready after the wait; completed evaluations are saved on HF")
