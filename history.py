"""Read local conversation sources without modifying application files."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from .common import read_json, text_content


def default_sources():
    codex = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return {
        "codex": {"path": str(codex), "available": any((codex / name).is_dir() for name in ("sessions", "archived_sessions"))},
        "opencode": {"path": str(data_home / "opencode"), "available": shutil.which("opencode") is not None},
        "doubao": {"path": None, "available": False,
                   "reason": "No verified official local transcript path. Use --source doubao --path a supported JSON export."},
    }


def record(source, session, messages):
    key = hashlib.sha256(f"{source}:{session}".encode()).hexdigest()[:24]
    return {"source": source, "session_id": key, "messages": messages}


def codex_sessions(root):
    root = Path(root).expanduser()
    if root.is_file():
        paths = [root]
    elif root.name in {"sessions", "archived_sessions"}:
        paths = sorted(root.rglob("rollout-*.jsonl"))
    else:
        paths = sorted({path for name in ("sessions", "archived_sessions")
                        for path in (root / name).rglob("rollout-*.jsonl")})
    for path in paths:
        messages = []
        session = str(path)
        pending = None
        answer = ""
        final = False
        user_source = None

        def flush():
            if pending and answer:
                messages.extend([{"role": "user", "content": pending},
                                 {"role": "assistant", "content": answer}])

        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                kind = row.get("type")
                payload = row.get("payload", {})
                if not isinstance(payload, dict):
                    continue
                event = payload.get("type")
                if kind == "session_meta":
                    session = payload.get("id", session)
                if kind == "event_msg" and event in {"turn_aborted", "task_aborted"}:
                    pending, answer, final = None, "", False
                if kind == "event_msg" and event in {"task_complete", "turn_complete"}:
                    completion = payload.get("last_agent_message")
                    if pending and isinstance(completion, str) and completion.strip():
                        answer, final = completion.strip(), True
                role, text = None, ""
                if kind == "event_msg" and event == "user_message":
                    role, text = "user", text_content(payload.get("message", ""))
                elif kind == "response_item" and event == "message":
                    role, text = payload.get("role"), text_content(payload.get("content", []))
                text = text.strip()
                if not text:
                    continue
                if role == "user":
                    if text.startswith(("<environment_context>", "<user_instructions>", "# AGENTS.md instructions")):
                        continue
                    if text.casefold().startswith("the following is the codex agent history whose request action"):
                        flush()
                        pending, answer, final = None, "", False
                        continue
                    if pending == text and not answer and kind != user_source:
                        user_source = "both"
                        continue
                    flush()
                    pending, answer, final, user_source = text, "", False, kind
                elif role == "assistant" and pending:
                    phase = payload.get("phase", payload.get("channel"))
                    if phase in {"analysis", "commentary", "summary"}:
                        continue
                    if phase == "final_answer":
                        answer = answer + "\n\n" + text if final else text
                        final = True
                    elif not final:
                        answer = text
        flush()
        if messages:
            yield record("codex", session, messages)


def normalize_export(value, source, identity):
    if isinstance(value, list):
        # Lists of messages form one session; lists of sessions are expanded.
        if value and all(isinstance(item, dict) and ("role" in item or "from" in item or "info" in item) for item in value):
            value = {"messages": value}
        else:
            for index, item in enumerate(value):
                yield from normalize_export(item, source, f"{identity}:{index}")
            return
    if not isinstance(value, dict):
        return
    if "sessions" in value:
        yield from normalize_export(value["sessions"], source, identity)
        return
    entries = value.get("messages", value.get("conversations"))
    if not isinstance(entries, list):
        raise ValueError(f"{source}: unsupported export schema in {identity}; expected messages or conversations")
    messages = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("info", entry)
        if not isinstance(metadata, dict):
            continue
        role = metadata.get("role", metadata.get("from"))
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        if role not in {"user", "assistant"}:
            continue
        if metadata.get("error") or metadata.get("finish") in {"length", "content-filter", "error"}:
            # Break context at an interrupted answer.
            messages.append({"role": "break", "content": ""})
            continue
        parts = entry.get("parts", entry.get("content", entry.get("value", entry.get("text", ""))))
        text = text_content(parts).strip()
        if text:
            messages.append({"role": role, "content": text})
    session = value.get("id") or value.get("info", {}).get("id") or identity
    if messages:
        yield record(source, session, messages)


def exported_sessions(path, source):
    path = Path(path).expanduser()
    paths = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    for file in paths:
        yield from normalize_export(read_json(file), source, str(file))


def opencode_sessions():
    executable = shutil.which("opencode")
    if not executable:
        raise ValueError("OpenCode CLI was not found. Install it or pass --path to an exported JSON file.")
    listed = subprocess.run([executable, "session", "list", "--format", "json"],
                            capture_output=True, text=True, encoding="utf-8", timeout=120)
    if listed.returncode:
        raise ValueError("OpenCode session listing failed. Check the installed CLI or use --path.")
    sessions = json.loads(listed.stdout)
    if isinstance(sessions, dict):
        sessions = sessions.get("sessions", sessions.get("data", []))
    if not isinstance(sessions, list):
        raise ValueError("Unsupported OpenCode session list format")
    for session in sessions:
        ident = session.get("id", session.get("sessionID"))
        if not ident:
            continue
        # Current and legacy command spellings; never pass transcript text to a shell.
        for command in ([executable, "session", "export", ident], [executable, "export", ident]):
            exported = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=120)
            if exported.returncode == 0:
                yield from normalize_export(json.loads(exported.stdout), "opencode", ident)
                break
        else:
            raise ValueError(f"OpenCode export failed for session {ident}; check CLI version")
