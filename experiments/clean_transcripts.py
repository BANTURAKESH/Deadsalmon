"""Make agent transcripts safe to publish.

    python experiments/clean_transcripts.py

Keeps what each agent wrote, ran and saw, which model answered, its error messages and its cost. Drops account details, session ids and timings, and
replaces the home folder, the temp folder and the user name. Originals move to private/, which git ignores.
Read the result before publishing it: this only knows about the details listed here.
"""
import getpass
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMP = re.compile(r"(?:/private)?/var/folders/[\w+-]+/[\w+-]+(?:/T\b)?|-private-var-folders-[^-/\s]+-[^-/\s]+-T\b")
SESSION_ID = re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b")
PARTS = {
    "text": ("type", "text"),
    "thinking": ("type", "thinking"),
    "tool_use": ("type", "id", "name", "input"),
    "tool_result": ("type", "tool_use_id", "content", "is_error"),
}
ITEM = ("id", "type", "text", "command", "aggregated_output", "exit_code", "status", "changes", "message")
RESULT = ("type", "subtype", "is_error", "num_turns", "total_cost_usd", "duration_ms", "result", "errors")
# Claude Code writes this event when it goes on with another model than the requested one, for example after a safety filter.
MODEL_CHANGE = ("type", "subtype", "original_model", "fallback_model", "api_refusal_category")
USAGE = ("inputTokens", "outputTokens", "costUSD")


def pick(source, keys):
    return {key: source[key] for key in keys if key in source}


def publishable(event):
    """The parts of an event worth publishing, or None."""
    kind = event.get("type")
    if kind in ("assistant", "user"):
        content = event["message"]["content"]
        if isinstance(content, list):
            content = [pick(part, PARTS[part["type"]]) for part in content
                       if part["type"] in PARTS and part.get("thinking") != ""]
        return {"type": kind, "message": {**pick(event["message"], ("model", "role")), "content": content}} if content else None
    if kind == "result":
        used = event.get("modelUsage")
        return {**pick(event, RESULT), **({"modelUsage": {model: pick(usage, USAGE) for model, usage in used.items()}} if used else {})}
    if kind == "system" and event.get("subtype") == "init":
        return pick(event, ("type", "subtype", "model", "tools", "claude_code_version"))
    if kind == "system" and "fallback_model" in event:
        return pick(event, MODEL_CHANGE)
    if kind == "item.completed":
        return {"type": kind, "item": pick(event["item"], ITEM)}
    if kind == "turn.completed":
        return pick(event, ("type", "usage"))
    if kind in ("error", "turn.failed"):
        return pick(event, ("type", "message", "error"))
    return None


def replace_names(value, home, user):
    if isinstance(value, str):
        value = SESSION_ID.sub("<id>", TEMP.sub("<temp>", value)).replace(home, "<home>")
        return re.sub(rf"\b{re.escape(user)}\b", "user", value, flags=re.IGNORECASE)
    if isinstance(value, list):
        return [replace_names(item, home, user) for item in value]
    if isinstance(value, dict):
        return {key: replace_names(item, home, user) for key, item in value.items()}
    return value


def clean(text, home, user):
    kept = []
    for line in text.splitlines():
        try:
            event = publishable(json.loads(line))
        except ValueError:  # a line cut off when an agent timed out
            continue
        if event:
            kept.append(json.dumps(replace_names(event, home, user), ensure_ascii=False) + "\n")
    return "".join(kept)


def keep_original_and_clean(path, root, home, user):
    text = path.read_text()
    cleaned = clean(text, home, user)
    if cleaned == text:
        return False
    original = root / "private" / path.relative_to(root)
    if original.exists():
        raise FileExistsError(f"{original} already holds another original")
    original.parent.mkdir(parents=True, exist_ok=True)
    path.rename(original)
    path.write_text(cleaned)
    return True


def main():
    paths = sorted((ROOT / "results").glob("*/*/transcript.jsonl"))
    changed = sum(keep_original_and_clean(path, ROOT, str(Path.home()), getpass.getuser()) for path in paths)
    print(f"cleaned {changed} of {len(paths)} transcripts")


if __name__ == "__main__":
    main()
