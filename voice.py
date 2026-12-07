"""User-language cleaning and continuation targets reused from the original SFP scripts."""

import re

FENCE = re.compile(r"^\s*(\x60{3,}|~{3,})")

PROMPT = re.compile(
    r"^\s*(?:PS [A-Z]:\\[^>]*>|[A-Z]:\\[^>]*>|"
    r"(?:\([^)]+\)\s*)?[\w.-]+@[\w.-]+:[^$#]*[$#])\s*",
    re.IGNORECASE,
)

COMMAND = re.compile(
    r"^\s*(?:(?:[A-Z_][A-Z0-9_]*=\S+\s+)*"
    r"(?:sudo\s+)?(?:cd|ls|dir|pwd|echo|cat|cp|mv|rm|mkdir|chmod|grep|rg|find|"
    r"curl|wget|git|scp|ssh|pip3?|python3?|conda|uv|llamafactory-cli|"
    r"nvidia-smi|bash|sh|powershell|Get-ChildItem|Get-Content|Set-Location|"
    r"Join-Path|Test-Path|Copy-Item|New-Item|Write-Host|docker)(?:\s|$)|"
    r"(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*=|"
    r"\$[\w:]+\s*=|"
    r"(?:from\s+[\w.]+\s+import\b|import\s+[\w.]|def\s+\w+\s*\(|"
    r"class\s+\w+[:(]|print\s*\(|Traceback \(most recent call last\):|"
    r"File \"[^\"]+\", line \d+|(?:[A-Z]\w*Error|Exception):))",
    re.IGNORECASE,
)

HEREDOC = re.compile(r"<<-?\s*['\"]?([A-Za-z_]\w*)")

CONTINUATION = re.compile(r"^\s*(?:>>|>)\s")

CODE_LINE = re.compile(r'^\s*(?:[{}\[\],]+|".+"\s*:.*|[-\w]+:\s+(?:true|false|\d[\d.,]*))\s*,?\s*$', re.I)

INLINE = re.compile(r"\x60([^\x60\n]+)\x60")

HAN = re.compile(r"[\u3400-\u9fff]")

CLAUSE_END = re.compile(r"[，。！？、；：,.!?;:\n]")

PROSE_AFTER_TOOL = re.compile(
    r"^\s*(?:python|git|conda|docker|powershell|bash)(?:\s+)[\u3400-\u9fff]", re.I
)

def clean_user_text(text):
    kept = []
    fence = ""
    heredoc = ""
    continued = False
    for line in text.splitlines():
        marker = FENCE.match(line)
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence):
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        if heredoc:
            if line.strip() == heredoc:
                heredoc = ""
            continue
        command = PROMPT.sub("", line, count=1)
        bare_command = COMMAND.match(line) and not PROSE_AFTER_TOOL.match(line)
        if command != line or continued or CONTINUATION.match(line) or bare_command:
            marker = HEREDOC.search(command)
            if marker:
                heredoc = marker[1]
            continued = command.rstrip().endswith(("\\", chr(96)))
            continue
        if CODE_LINE.fullmatch(line):
            continue
        kept.append(INLINE.sub(lambda match: "" if COMMAND.match(match[1]) else match[0], line))
    return "\n".join(kept).strip()

def make_voice_example(text):
    if not 24 <= len(text) <= 800 or len(HAN.findall(text)) < 14:
        return None
    left, right = 8, len(text) - 8
    points = [m.end() for m in CLAUSE_END.finditer(text) if left <= m.end() <= right]
    if not points:
        points = [index for index in range(left, right + 1)
                  if HAN.fullmatch(text[index - 1]) and HAN.fullmatch(text[index])]
    if not points:
        return None
    split = min(points, key=lambda index: abs(index - len(text) / 2))
    prefix, suffix = text[:split].rstrip(), text[split:].lstrip()
    if not HAN.search(suffix):
        return None
    return {"conversations": [
        {"from": "human", "value": "沿用这位用户的表达方式，直接续写下面这段话：\n" + prefix},
        {"from": "gpt", "value": suffix},
    ]}
