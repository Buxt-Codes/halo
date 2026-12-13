"""Modal launcher for the GemmaSpan run: train on one H100 with resume after pre-emption, then score a model.

modal run competition/modal/launch_span.py --action upload --data_dir <dir with train.jsonl, dev.jsonl>
modal run competition/modal/launch_span.py --action train
modal run competition/modal/launch_span.py --action eval
"""

import os
import pathlib
import subprocess
import threading

import modal
import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
WORKDIR = "/workspace"
RECIPE = "examples/span/gemma4/gemma4-e2b-span.yaml"
DATA, CKPT, HF = "/vol/data", "/vol/ckpt", "/vol/hf"
BASE_MODEL = "google/gemma-4-E2B"
EVAL_DATA = "buxtcodes/GemmaSpan-eval"
RUN = "gemmaspan-e2b"

app = modal.App("gemmaspan")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper").add_local_dir(
    str(REPO), WORKDIR, copy=True, ignore=[".git", "**/__pycache__", "wandb", "competition/dataset_code", "docker"]
)
volumes = {
    name: modal.Volume.from_name(f"gemmaspan-{name}", create_if_missing=True) for name in ("data", "ckpt", "hf")
}
mounts = {DATA: volumes["data"], CKPT: volumes["ckpt"], HF: volumes["hf"]}
env = {
    "HF_HOME": HF,
    "HF_DATASETS_CACHE": f"{HF}/datasets",
    "TMPDIR": "/tmp",
    "HALO_DATA_ROOT": "/tmp",
    "HALO_MEMORY_CAP_GIB": "76",  # an H100 holds 79.6 GiB
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
h100 = {"image": image, "volumes": mounts, "gpu": "H100", "cpu": 8, "memory": 65536}


def _commit_every(seconds: float, stop: threading.Event):
    while not stop.wait(seconds):
        volumes["ckpt"].commit()


def _run(argv: list[str]):
    """Runs ``argv`` in the repo, committing the checkpoint volume every five minutes so a retried container resumes."""
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300.0, stop), daemon=True).start()
    try:
        subprocess.run(argv, cwd=WORKDIR, check=True, env={**os.environ, **env})
    finally:
        stop.set()
        volumes["ckpt"].commit()


def _resolve_latest_checkpoint() -> str:
    steps = {
        int(path.parent.name.split("-")[1]): path.parent
        for path in pathlib.Path(CKPT, RUN).glob("checkpoint-*/trainer_state.json")
    }
    return str(steps[max(steps)])


@app.function(image=image, volumes=mounts, cpu=8, memory=32768, timeout=3600)
def prepare():
    volumes["data"].reload()
    _run(
        [
            "python", "scripts/before_training/prepare_span_dataset.py",
            "--train", f"{DATA}/train.jsonl", "--dev", f"{DATA}/dev.jsonl", "--output_dir", f"{DATA}/span",
        ]
    )  # fmt: skip
    volumes["data"].commit()


@app.function(
    **h100, timeout=24 * 3600, retries=modal.Retries(max_retries=5, initial_delay=10.0, backoff_coefficient=2.0)
)
def train():
    volumes["ckpt"].reload()
    output_dir = f"{CKPT}/{RUN}"
    recipe = yaml.safe_load(pathlib.Path(WORKDIR, RECIPE).read_text())
    recipe.update(dataset=[f"{DATA}/span"], output_dir=output_dir, model_name_or_path=BASE_MODEL)
    pathlib.Path("/tmp/recipe.yaml").write_text(yaml.safe_dump(recipe))
    resume = any(pathlib.Path(output_dir).glob("checkpoint-*/trainer_state.json"))
    _run(
        [
            "torchrun", "--nproc_per_node=1", "competition/modal/capped_run.py", "scripts/training/span.py", "/tmp/recipe.yaml",
            "--report_to=none", *(["--resume_from_checkpoint=true"] if resume else []),
        ]
    )  # fmt: skip


@app.function(**h100, timeout=6 * 3600)
def evaluate(model: str, seed: int, label: str):
    volumes["ckpt"].reload()
    out = pathlib.Path(CKPT, "eval")
    out.mkdir(exist_ok=True)
    model = _resolve_latest_checkpoint() if model == "latest" else model
    _run(
        [
            "python", "scripts/inference/span/evaluate.py", "--model", model, "--eval_data", EVAL_DATA,
            "--seed", str(seed), "--output", str(out / f"{label}_seed{seed}.json"),
        ]
    )  # fmt: skip


@app.local_entrypoint()
def main(action: str, data_dir: str = ""):
    if action == "upload":
        with volumes["data"].batch_upload(force=True) as batch:
            for name in ("train.jsonl", "dev.jsonl"):
                batch.put_file(str(pathlib.Path(data_dir, name)), f"/{name}")
        prepare.remote()
    elif action == "train":
        train.remote()
    elif action == "eval":
        jobs = [(BASE_MODEL, seed, "base") for seed in range(3)] + [("latest", seed, "trained") for seed in range(3)]
        for _ in evaluate.starmap(jobs):
            pass
    else:
        raise SystemExit(f"unknown action {action!r}")
