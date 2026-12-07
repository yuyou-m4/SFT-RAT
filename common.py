"""Small shared file and message helpers."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".sfp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(text_content(part) for part in value if isinstance(part, (str, dict)))
    if isinstance(value, dict):
        if value.get("type") in {"reasoning", "tool", "tool_use", "tool_result"}:
            return ""
        return value.get("text", value.get("value", "")) or ""
    return ""


REDACTIONS = [
    (r"-----BEGIN [^\n]*PRIVATE KEY-----[\s\S]*?-----END [^\n]*PRIVATE KEY-----", "[PRIVATE_KEY]"),
    (r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", "Bearer [TOKEN]"),
    (r"\b(?:sk-[\w-]{16,}|gh[pousr]_[\w]{16,}|github_pat_[\w]{16,}|AKIA[A-Z0-9]{16})\b", "[TOKEN]"),
    (r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[EMAIL]"),
    (r"(?i)(?:/home/|/Users/|[A-Z]:[\\/]Users[\\/])[^\s\"'<>，。]+", "[LOCAL_PATH]"),
    (r"(?i)\b(api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[\"']?[^\s\"',;]+", r"\1=[SECRET]"),
]


def redact(text):
    for pattern, replacement in REDACTIONS:
        text = re.sub(pattern, replacement, text)
    return text.strip()
