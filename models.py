"""Locate complete local Hugging Face model directories."""

import os
from pathlib import Path

from .common import read_json


TEMPLATES = {"qwen3_vl": "qwen3_vl_nothink", "qwen3": "qwen3_nothink"}


def model_details(path):
    path = Path(path).expanduser().resolve()
    if not (path / "config.json").is_file():
        return None
    config = read_json(path / "config.json")
    if not isinstance(config, dict):
        return None
    kind = config.get("model_type")
    has_weights = any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").is_file()
    has_tokenizer = (path / "tokenizer.json").is_file() or (path / "tokenizer.model").is_file()
    weight_indexes = list(path.glob("*.index.json"))
    complete = has_weights and has_tokenizer
    for index in weight_indexes:
        mapping = read_json(index).get("weight_map", {})
        if mapping and not all((path / filename).is_file() for filename in set(mapping.values())):
            complete = False
    return {"path": str(path), "model_type": kind, "complete": bool(complete),
            "supported": kind in TEMPLATES, "template": TEMPLATES.get(kind)}


def discover_models(extra_roots=()):
    hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
    hub = Path(os.environ.get("HF_HUB_CACHE") or hf_home / "hub")
    roots = [hub, Path.home() / "models", Path.home() / "MODELS", Path.cwd() / "models"]
    roots.extend(Path(path).expanduser() for path in extra_roots)
    found = {}
    for root in roots:
        if not root.is_dir():
            continue
        for config in root.rglob("config.json"):
            try:
                details = model_details(config.parent)
            except (OSError, ValueError):
                continue
            if details:
                found[details["path"]] = details
    return sorted(found.values(), key=lambda item: item["path"])
