"""Automatic first-stage SFT construction with per-session references."""

from collections import Counter
import hashlib
import json
import random
import re

from .common import redact, write_json
from .voice import clean_user_text, make_voice_example


NEGATIVE = re.compile(r"不对|搞错|答错|没听懂|胡说|重复输出|废话太多|回答太长|不是这个意思|that's wrong|incorrect answer", re.I)
DEPENDENT = re.compile(r"^(?:继续|接着|那呢|然后呢|好的|可以|就这样|按这个|那这个|上面|刚才)")


def rejection(question, answer, next_user):
    if not question or not answer:
        return "empty_pair"
    if "\ufffd" in question or "\ufffd" in answer or "\x00" in question + answer:
        return "invalid_characters"
    if NEGATIVE.search(next_user[:180]):
        return "explicit_negative_followup"
    if len(answer) < 2:
        return "empty_answer"
    if len(answer) > 16000:
        return "very_long_answer"
    if re.search(r"[^。！？.!?\n]{600,}", answer):
        return "long_unpunctuated_span"
    lines = [line.strip() for line in answer.splitlines() if len(line.strip()) >= 12]
    if any(count >= 3 for count in Counter(lines).values()):
        return "repeated_lines"
    fenced = re.findall(r"```[\s\S]*?(?:```|$)", answer)
    if sum(map(len, fenced)) > max(300, len(answer) * .5):
        return "code_dominated_answer"
    return None


def build_dataset(sessions, directory, voice_ratio=.3, seed=42):
    stats = Counter()
    seen_sessions = set()
    seen_targets = set()
    messages_by_id = {}
    targets = []
    user_pool = {}

    def store_message(role, content):
        key = hashlib.sha256((role + "\n" + content).encode()).hexdigest()[:24]
        messages_by_id[key] = {"from": "human" if role == "user" else "gpt", "value": content}
        return key

    for session in sessions:
        if session["session_id"] in seen_sessions:
            stats["duplicate_sessions"] += 1
            continue
        seen_sessions.add(session["session_id"])
        stats["sessions_read"] += 1
        history = []
        pending = None
        entries = session["messages"]
        for index, message in enumerate(entries):
            role = message["role"]
            if role == "break":
                history, pending = [], None
                continue
            if role == "user":
                if pending is not None:
                    history = []
                pending = redact(clean_user_text(message["content"]))
                if pending:
                    user_pool[pending] = True
                continue
            if role != "assistant" or pending is None:
                continue
            question, answer = pending, redact(message["content"])
            pending = None
            followup = next((item["content"] for item in entries[index+1:]
                             if item["role"] == "user"), "")
            reason = rejection(question, answer, followup)
            if not reason and not history and DEPENDENT.search(question):
                reason = "missing_context"
            if reason:
                stats[reason] += 1
                history = []
                continue
            query_id = store_message("user", question)
            answer_id = store_message("assistant", answer)
            history = history + [query_id, answer_id]
            # Preserve differing context, but remove identical repeated transcripts.
            key = tuple(history)
            if key in seen_targets:
                stats["duplicate_examples"] += 1
                continue
            seen_targets.add(key)
            targets.append({"session_id": session["session_id"], "message_ids": history})
            stats["assistant_examples"] += 1

    rows = [{"conversations": [messages_by_id[key] for key in item["message_ids"]]}
            for item in targets]
    voices = [example for text in user_pool if (example := make_voice_example(text))]
    random.Random(seed).shuffle(voices)
    voice_count = min(len(voices), int(len(rows) * voice_ratio))
    rows.extend(voices[:voice_count])
    stats["user_voice_examples"] = voice_count
    stats["training_examples"] = len(rows)
    if not rows:
        raise ValueError("No usable training examples after automatic filtering. See source format and history completeness.")
    random.Random(seed).shuffle(rows)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "train.json", rows)
    write_json(directory / "dataset_info.json", {
        "personal_style": {"file_name": "train.json", "formatting": "sharegpt"}
    })
    write_json(directory / "corpus.json", {"messages": messages_by_id, "targets": targets})
    write_json(directory / "report.json", dict(stats))
    print(json.dumps(dict(stats), ensure_ascii=False, indent=2))
    return directory
