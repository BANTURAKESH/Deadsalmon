import json

import pytest
from clean_transcripts import ROOT, clean, keep_original_and_clean

HOME = "/Users/pat"
TEMP = "/private/var/folders/8t/abc123/T/cohort-x1"
CLAUDE = [
    {"type": "system", "subtype": "init", "cwd": TEMP, "session_id": "S1", "model": "m", "tools": ["Bash"]},
    {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {"five_hour": {"utilization": 0.44}}}},
    {"type": "assistant", "session_id": "S1", "uuid": "U1", "request_id": "R1", "message": {"model": "m", "id": "msg_1", "content": [
        {"type": "thinking", "thinking": "", "signature": "SIG"},
        {"type": "thinking", "thinking": "maybe repeats", "signature": "SIG"},
        {"type": "text", "text": "Looking at the data."},
        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": f"ls -la {HOME}/x"}, "caller": "c"}]}},
    {"type": "user", "timestamp": "2026", "tool_use_result": {"stdout": "copy"}, "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": False, "content": f"drwx 5 pat  staff {TEMP}/data.csv"}]}},
    {"type": "result", "subtype": "success", "num_turns": 3, "total_cost_usd": 0.1, "credential_expires_at": 9, "result": "done"},
]
CODEX = [
    {"type": "thread.started", "thread_id": "T1"},
    {"type": "item.started", "item": {"id": "i1", "type": "command_execution", "command": "ls"}},
    {"type": "item.completed", "item": {"id": "i1", "type": "command_execution", "command": "ls", "aggregated_output": f"{TEMP}/a", "exit_code": 0}},
    {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}},
]

ERRORS = [
    {"type": "error", "message": f"stream disconnected: {HOME}/x was not found", "thread_id": "T1"},
    {"type": "turn.failed", "error": {"message": f"pat has no server, see {TEMP}/log"}, "thread_id": "T1"},
    {"type": "item.completed", "item": {"id": "i2", "type": "error", "message": f"unknown model in {HOME}/.codex"}},
    {"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": "S1", "errors": [f"cannot reach the server from {HOME}"]},
]

SWITCHED = [
    {"type": "system", "subtype": "init", "model": "new-model"},
    {"type": "system", "subtype": "model_refusal_fallback", "trigger": "refusal", "original_model": "new-model", "fallback_model": "old-model",
     "request_id": "R1", "api_refusal_category": "bio", "api_refusal_explanation": "free text", "content": "Free text for the user.",
     "session_id": "S1", "uuid": "U1", "written_at": "2026"},
    {"type": "assistant", "message": {"model": "old-model", "content": [{"type": "text", "text": "Hello."}]}},
    {"type": "result", "subtype": "success", "session_id": "S1", "modelUsage": {
        "new-model": {"inputTokens": 5, "outputTokens": 0, "costUSD": 0.01, "provider": "P1"},
        "old-model": {"inputTokens": 7, "outputTokens": 9, "costUSD": 0.02, "contextWindow": 200}}},
]


def lines(events):
    return "".join(json.dumps(event) + "\n" for event in events)


def cleaned(events):
    return clean(lines(events), home=HOME, user="pat")


def test_account_details_and_ids_are_dropped():
    text = cleaned(CLAUDE) + cleaned(CODEX)
    for private in ("S1", "U1", "R1", "msg_1", "SIG", "utilization", "credential", "T1", "2026"):
        assert private not in text


def test_the_home_folder_temp_folder_and_user_name_are_replaced():
    text = cleaned(CLAUDE) + cleaned(CODEX)
    assert "pat " not in text and HOME not in text and "abc123" not in text
    assert "ls -la <home>/x" in text and "drwx 5 user  staff <temp>/cohort-x1/data.csv" in text


def test_a_temp_path_flattened_into_a_folder_name_is_replaced():
    event = {"type": "item.completed", "item": {"type": "agent_message", "text": "projects/-private-var-folders-8t-abc123-T-cohort-x1/a"}}
    assert "abc123" not in cleaned([event])


def test_a_session_id_inside_a_path_is_replaced():
    path = f"{HOME}/.claude/projects/x/3ce7587b-6023-4b79-9816-bb04652847ba/tool-results/a.txt"
    event = {"type": "item.completed", "item": {"type": "agent_message", "text": path}}
    assert "<home>/.claude/projects/x/<id>/tool-results/a.txt" in cleaned([event])


def test_words_that_only_contain_the_user_name_are_kept():
    event = {"type": "item.completed", "item": {"type": "agent_message", "text": "patients and path"}}
    assert "patients and path" in cleaned([event])


def test_what_the_agent_wrote_ran_and_saw_is_kept():
    events = [json.loads(line) for line in cleaned(CLAUDE).splitlines()]
    said = events[1]["message"]["content"]
    assert [part["type"] for part in said] == ["thinking", "text", "tool_use"]
    assert events[2]["message"]["content"][0]["tool_use_id"] == said[2]["id"]
    assert events[-1]["total_cost_usd"] == 0.1 and events[-1]["num_turns"] == 3
    codex = [json.loads(line) for line in cleaned(CODEX).splitlines()]
    assert codex[0]["item"]["command"] == "ls" and codex[1]["usage"]["input_tokens"] == 5


def test_error_messages_are_kept_without_names_and_ids():
    events = [json.loads(line) for line in cleaned(ERRORS).splitlines()]
    assert events == [
        {"type": "error", "message": "stream disconnected: <home>/x was not found"},
        {"type": "turn.failed", "error": {"message": "user has no server, see <temp>/cohort-x1/log"}},
        {"type": "item.completed", "item": {"id": "i2", "type": "error", "message": "unknown model in <home>/.codex"}},
        {"type": "result", "subtype": "error_during_execution", "is_error": True, "errors": ["cannot reach the server from <home>"]},
    ]


def test_a_change_of_model_is_kept_without_ids_or_free_text():
    events = [json.loads(line) for line in cleaned(SWITCHED).splitlines()]
    assert events[1] == {"type": "system", "subtype": "model_refusal_fallback", "original_model": "new-model", "fallback_model": "old-model",
                         "api_refusal_category": "bio"}
    assert events[3]["modelUsage"] == {"new-model": {"inputTokens": 5, "outputTokens": 0, "costUSD": 0.01},
                                       "old-model": {"inputTokens": 7, "outputTokens": 9, "costUSD": 0.02}}


def test_the_saved_transcripts_are_clean_already():
    """New rules for what is kept must not change a published transcript."""
    for path in sorted((ROOT / "results").glob("*/*/transcript.jsonl")):
        assert clean(path.read_text(), home=HOME, user="nobody-of-this-name") == path.read_text(), path.parent.name


@pytest.mark.parametrize("events", [CLAUDE, CODEX, ERRORS, SWITCHED])
def test_cleaning_twice_changes_nothing(events):
    assert clean(cleaned(events), home=HOME, user="pat") == cleaned(events)


def test_the_original_is_kept_and_never_overwritten(tmp_path):
    path = tmp_path / "results" / "agents" / "run" / "transcript.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(lines(CLAUDE))
    keep_original_and_clean(path, tmp_path, home=HOME, user="pat")
    original = tmp_path / "private" / "results" / "agents" / "run" / "transcript.jsonl"
    assert original.read_text() == lines(CLAUDE) and path.read_text() == cleaned(CLAUDE)
    keep_original_and_clean(path, tmp_path, home=HOME, user="pat")
    assert original.read_text() == lines(CLAUDE)
    path.write_text(lines(CODEX))
    with pytest.raises(FileExistsError):
        keep_original_and_clean(path, tmp_path, home=HOME, user="pat")
    assert original.read_text() == lines(CLAUDE) and path.read_text() == lines(CODEX)


def test_a_temp_path_that_an_agent_cut_short_is_still_replaced():
    line = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "cd /private/var/folders/8t/abc123_x0000gn, then ls"}]}})
    assert "cd <temp>, then ls" in clean(line, "/Users/someone", "someone")
