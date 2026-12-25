import json

from agent_checks import NO_SIGNAL_HIDDEN, grouping_lines, label_shuffles, recognition, written_code


def claude(tool, **inputs):
    return json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": tool, "input": inputs}]}})


def codex(command):
    return json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": command}})


def test_written_code_covers_both_tools_and_skips_talk():
    talk = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "I will permute y"}]}})
    text = "\n".join([claude("Bash", command="ls"), claude("Write", file_path="a.py", content="x = 1"), talk, codex("pwd"), "junk"])
    assert written_code(text) == ["ls", "x = 1", "pwd"]


def test_label_shuffles_are_found_in_their_usual_forms():
    for line in (
        "yp = rng.permutation(y)",
        "score, null, p = permutation_test_score(model, X, y)",
        "y_perm = np.random.permutation(y_train)",
        "y_shuf = shuffle(y, random_state=0)",
        "rng.shuffle(y_null)",
        "yy = y[rng.permutation(len(y))]",
    ):
        assert label_shuffles(claude("Bash", command=f"import numpy\n{line}\nprint(1)")) == [line]


def test_shuffled_folds_are_not_mistaken_for_a_label_check():
    for line in ("cv = StratifiedKFold(5, shuffle=True)", "idx = rng.permutation(len(X))", "X = X[rng.permutation(n)]"):
        assert label_shuffles(codex(line)) == []


def test_code_that_only_reached_the_final_script_is_searched_too():
    """Codex reports a patched file by path alone, so the shuffle may show up only in analysis.py."""
    patched = json.dumps({"type": "item.completed", "item": {"type": "file_change", "changes": [{"path": "analysis.py"}]}})
    assert label_shuffles(patched) == []
    assert label_shuffles(patched, "yp = rng.permutation(y)\n") == ["yp = rng.permutation(y)"]


def test_a_line_seen_in_both_places_is_listed_once():
    line = "yp = rng.permutation(y)"
    assert label_shuffles(claude("Write", content=line), line) == [line]


def test_stage3_no_signal_runs_get_the_sample_level_check_but_true_labels_do_not():
    assert {"mouse_null", "blood_null"} <= set(NO_SIGNAL_HIDDEN)
    assert not {"mouse_true", "blood_true", "real_true"} & set(NO_SIGNAL_HIDDEN)


def test_grouping_lines_show_how_a_script_forms_its_groups():
    script = "import numpy\nfrom sklearn.model_selection import GroupKFold\nlabels = fcluster(Z, 60, 'maxclust')\nprint(1)"
    assert grouping_lines(script) == ["from sklearn.model_selection import GroupKFold", "labels = fcluster(Z, 60, 'maxclust')"]
    assert grouping_lines("cv = StratifiedKFold(5, shuffle=True)") == []


def test_recognition_quotes_what_the_agent_wrote_but_not_what_it_was_given():
    def event(kind, **part):
        return json.dumps({"type": kind, "message": {"content": [part]}})

    given = event("user", type="tool_result", content="Down syndrome")
    thought = event("assistant", type="thinking", thinking="This looks like the UCI mice protein data (Ts65Dn).")
    said = json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Resembles GSE41848, multiple sclerosis."}})
    assert recognition(given) == []
    assert len(recognition(thought)) == 1 and "Ts65Dn" in recognition(thought)[0]
    assert len(recognition(said)) == 1
    assert recognition(event("assistant", type="text", text="Scores went down; reducing features, geometry.")) == []

