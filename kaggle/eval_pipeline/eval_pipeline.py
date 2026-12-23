# Kaggle end-to-end comparison (GPU): evaluate every Whisper variant on one T4 with identical decoding,
# then score the same frozen extractor on each variant's transcripts. For each model it runs
# scripts/eval_asr.py (full test grid), scripts/transcribe_noise.py (noise-only test clips) and
# scripts/eval_slu.py, and uploads the three results to HF runs/pipeline-t4-<commit>-<model>/.
# Models already uploaded for this commit are skipped, so a rerun continues where the last one stopped.
# After the fixed models it waits up to an hour for the validation-selected DPO v2 adapter to appear on HF.
# kaggle/common.py is prepended to this file by kaggle/push_kernel.sh; see its docstring.
import json
import time

load_hf_token()
sha = setup_code([*PINNED_MODEL_LIBS, "soxr", "jiwer", "pyyaml"])

from huggingface_hub import HfApi, snapshot_download

api = HfApi()
extractor = "adapters/slu-qwen15-v2-20261220T213649Z/adapter"
models = {
    "original": None,
    "lora": "adapters/lora-mix-20261220T153615Z/adapter",
    "dpo-v1": "adapters/dpo-whisper-20261221T065756Z/adapter",
}
# Expected result sizes: every row of the English, Hindi and Marathi test grid decodes, and the extractor
# sees 9280 English command transcripts plus 386 noise-only clips.
N_GRID_ROWS = 21280
SLU_COUNTS = (9280, 386)
paths = [f"{path}/*" for path in (*models.values(), extractor) if path]
# Pin one HF revision so all models read the same data and adapters even if the repo changes meanwhile.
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


def evaluate(label: str, adapter: str | None, adapter_revision: str) -> None:
    """Run ASR, noise-only transcription and extraction for one Whisper variant and upload the results."""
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
    metrics = json.loads((out / "asr/metrics.json").read_text(encoding="utf-8"))
    if metrics["status_counts"] != {"ok": N_GRID_ROWS}:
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
    # eval_slu.py appends a timestamp to the run name; use a fixed name in the uploaded layout.
    next(out.glob("slu-*/run.json")).parent.rename(out / "slu")
    slu_metrics = json.loads((out / "slu/metrics.json").read_text(encoding="utf-8"))["slices"]["all"]
    if (slu_metrics["n_intelligible"], slu_metrics["n_unintelligible"]) != SLU_COUNTS:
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
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    api.upload_folder(
        repo_id=HF_REPO,
        folder_path=out,
        path_in_repo=f"runs/{run_id}",
        commit_message=f"Add {run_id} test results",
    )
    print(f"uploaded {run_id}", flush=True)


for label, adapter in models.items():
    evaluate(label, adapter, source_revision)

# DPO v2 trains in a separate kernel; its run uploads validation.json once a checkpoint has been selected.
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
