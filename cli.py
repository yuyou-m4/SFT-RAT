"""Command-line entry points for the v0.1 first-SFT workflow."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

from .common import read_json, write_json
from .data import build_dataset
from .history import codex_sessions, default_sources, exported_sessions, opencode_sessions
from .models import discover_models


def settings(workspace):
    path = workspace / "settings.json"
    return read_json(path) if path.is_file() else {"model_roots": [], "gpu": "0"}


def prepare(workspace, source="auto", path=None, voice_ratio=.3):
    discovered = default_sources()
    sources = [source] if source != "auto" else [name for name in ("codex", "opencode") if discovered[name]["available"]]
    if path and source == "auto":
        raise ValueError("Use --source with --path to identify the export format")
    if not sources:
        raise ValueError("No supported local history found. Run sfp discover or specify --source and --path.")
    sessions = []
    errors = []
    for name in sources:
        try:
            if name == "codex":
                sessions.extend(codex_sessions(path or discovered[name]["path"]))
            elif path:
                sessions.extend(exported_sessions(path, name))
            elif name == "opencode":
                sessions.extend(opencode_sessions())
            else:
                raise ValueError(discovered["doubao"]["reason"])
        except (ValueError, OSError) as exc:
            errors.append(f"{name}: {exc}")
    for error in errors:
        print(error, file=sys.stderr)
    if not sessions:
        raise ValueError("No readable complete conversations were imported")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    directory = build_dataset(sessions, workspace / "datasets" / name, voice_ratio=voice_ratio)
    write_json(directory / "sources.json", {"sources": sources, "import_errors": errors})
    write_json(workspace / "latest_dataset.json", {"dataset": str(directory)})
    print(f"Prepared dataset: {directory}")
    return directory


def select_model(args, workspace):
    configured = settings(workspace)
    if args.model:
        return args.model
    if configured.get("model"):
        return configured["model"]
    models = [item for item in discover_models(configured.get("model_roots", []))
              if item["supported"] and item["complete"]]
    if not models:
        raise ValueError("No supported complete model found. Specify --model or configure model_roots in settings.json.")
    if not sys.stdin.isatty():
        raise ValueError("Select a model explicitly with --model in noninteractive runs")
    for index, model in enumerate(models, 1):
        print(f"{index}. {model['path']}")
    selected = int(input("Model number: ")) - 1
    if not 0 <= selected < len(models):
        raise ValueError("Invalid model selection")
    return models[selected]["path"]


def main():
    parser = argparse.ArgumentParser(description="Local conversations → automatic preparation → first-stage LoRA SFT")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    discover = commands.add_parser("discover")
    discover.add_argument("--model-root", type=Path, action="append", default=[])
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--source", choices=("auto", "codex", "opencode", "doubao"), default="auto")
    prepare_parser.add_argument("--path", type=Path)
    prepare_parser.add_argument("--voice-ratio", type=float, default=.3)
    for name in ("train", "run"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path)
        command.add_argument("--gpu")
        command.add_argument("--epochs", type=float, default=3)
        command.add_argument("--learning-rate", type=float, default=5e-5)
        command.add_argument("--cutoff-len", type=int, default=4096)
        if name == "train":
            command.add_argument("--dataset", type=Path)
        else:
            command.add_argument("--source", choices=("auto", "codex", "opencode", "doubao"), default="auto")
            command.add_argument("--path", type=Path)
    chat_parser = commands.add_parser("chat")
    chat_parser.add_argument("--run", type=Path)
    chat_parser.add_argument("--gpu")
    chat_parser.add_argument("--compare", action="store_true")
    chat_parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()
    workspace = args.workspace.expanduser().resolve()
    try:
        if hasattr(args, "gpu") and args.gpu is None:
            args.gpu = settings(workspace).get("gpu", "0")
        if args.command == "init":
            workspace.mkdir(parents=True, exist_ok=True)
            path = workspace / "settings.json"
            if not path.exists():
                write_json(path, {"model_roots": [], "model": None, "gpu": "0"})
            print(f"Workspace: {workspace}\nSettings: {path}")
        elif args.command == "discover":
            roots = settings(workspace).get("model_roots", []) + args.model_root
            print(json.dumps({"sources": default_sources(), "models": discover_models(roots)}, ensure_ascii=False, indent=2))
        elif args.command == "prepare":
            if not 0 <= args.voice_ratio <= 1:
                raise ValueError("--voice-ratio must be between 0 and 1")
            prepare(workspace, args.source, args.path, args.voice_ratio)
        elif args.command in {"train", "run"}:
            if args.epochs <= 0 or args.learning_rate <= 0 or args.cutoff_len < 64:
                raise ValueError("Use positive epochs/LR and cutoff_len >= 64")
            model = select_model(args, workspace)
            if args.command == "run":
                directory = prepare(workspace, args.source, args.path)
            else:
                directory = args.dataset or Path(read_json(workspace / "latest_dataset.json")["dataset"])
            from .training import train
            run = train(workspace, str(model), directory, args.gpu, args.epochs, args.learning_rate, args.cutoff_len)
            print(f"Chat: sfp --workspace {workspace} chat --run {run} --gpu {args.gpu}")
        elif args.command == "chat":
            if args.max_new_tokens < 1:
                raise ValueError("--max-new-tokens must be positive")
            run = args.run or Path(read_json(workspace / "latest_run.json")["run"])
            from .chat import chat
            chat(run, args.gpu, args.compare, args.max_new_tokens)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"sfp: {exc}\n")
    except ImportError as exc:
        parser.exit(1, f"sfp: {exc}. Install training dependencies with pip install -e '.[train]'.\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted.\n")
