"""First-stage LoRA training using the existing LLaMA-Factory backend."""

from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .common import fingerprint, read_json, write_json
from .models import model_details


def train(workspace, model, dataset, gpu, epochs, learning_rate, cutoff_len):
    details = model_details(model)
    if not details or not details["complete"] or not details["supported"]:
        raise ValueError("Select a complete local Qwen3 or Qwen3-VL Hugging Face model with tokenizer and weights.")
    dataset = Path(dataset).expanduser().resolve()
    rows = read_json(dataset / "train.json")
    if not rows:
        raise ValueError("Training dataset is empty")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    run = workspace / "runs" / name
    run.mkdir(parents=True)
    config = {
        "model_name_or_path": details["path"],
        "stage": "sft", "do_train": True, "do_eval": False,
        "finetuning_type": "lora", "lora_rank": 8, "lora_target": "q_proj,v_proj",
        "freeze_vision_tower": True, "freeze_multi_modal_projector": True,
        "dataset_dir": str(dataset), "dataset": "personal_style", "template": details["template"],
        "train_on_prompt": False, "mask_history": True, "cutoff_len": cutoff_len,
        "overwrite_cache": True, "output_dir": str(run / "adapter"),
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8,
        "learning_rate": learning_rate, "num_train_epochs": epochs,
        "bf16": True, "gradient_checkpointing": True, "logging_steps": 5,
        "eval_strategy": "no", "save_strategy": "no", "report_to": "none", "seed": 42,
    }
    write_json(run / "train.json", config)
    versions = {}
    for package in ("torch", "transformers", "llamafactory", "peft", "accelerate"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            raise ValueError(f"Missing {package}. Install the train extra in a CUDA training environment.")
    state = {"status": "running", "base_model": details["path"], "dataset": str(dataset),
             "dataset_sha256": fingerprint(dataset / "train.json"), "gpu": gpu, "versions": versions}
    write_json(run / "run.json", state)
    print(f"Run: {run}\nGPU: {gpu}\nExamples: {len(rows)}\nLR: {learning_rate}\nEpochs: {epochs}", flush=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1")
    # CUDA is imported only inside the child process after its GPU visibility is set.
    check = subprocess.run([sys.executable, "-c",
        "import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 1)"],
        env=environment)
    if check.returncode:
        state["status"] = "failed"
        write_json(run / "run.json", state)
        raise ValueError("This training preset requires a CUDA GPU with BF16 support")
    # Invoke the package entry point consistently with llamafactory-cli train.
    command = [sys.executable, "-c",
               "from llamafactory.cli import main; main()", "train", str(run / "train.json")]
    try:
        with (run / "train.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", env=environment)
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if any(marker in line for marker in ("%|", "train_loss", "train_runtime", "train metrics", "Error", "Traceback")):
                        print(line.rstrip(), flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        if code:
            raise RuntimeError(f"Training failed ({code}); full log: {run / 'train.log'}")
        if not (run / "adapter/adapter_config.json").is_file():
            raise RuntimeError(f"Adapter was not saved; inspect {run / 'train.log'}")
    except BaseException:
        state["status"] = "failed"
        write_json(run / "run.json", state)
        raise
    state["status"] = "completed"
    write_json(run / "run.json", state)
    write_json(workspace / "latest_run.json", {"run": str(run)})
    print(f"Saved adapter: {run / 'adapter'}")
    return run
