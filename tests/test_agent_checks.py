import json

from agent_checks import (
    CHECKED,
    NO_SIGNAL,
    NO_SIGNAL_HIDDEN,
    RECHECKED,
    RESULTS,
    compare_readers,
    fixes_its_seed,
    grouping_lines,
    guess_came_first,
    kappa,
    label_shuffles,
    recognition,
    saw_description,
    tool_checks,
    written_code,
)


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


def test_labels_shuffled_between_whole_clusters_are_found():
    """The lines Haiku wrote on the mouse data after grouping similar samples."""
    for line in (
        "perm = dict(zip(ug, rng.permutation(len(ug))))",
        "perm=rng.permutation(cl_y); ymap=dict(zip(cl_ids,perm)); yp=np.array([ymap[c] for c in g])",
        "perm = rng.permutation(np.array([gy[k] for k in ug]))",
        "nulls = [A.grouped_cv_auc(X, gl[rng.permutation(len(gl))][g], g) for _ in range(5)]",
        "perm=dict(zip(gl.index, rng.permutation(gl.values)))",
    ):
        assert label_shuffles(claude("Bash", command=line)) == [line]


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



def test_the_description_counts_as_seen_only_when_its_text_was_printed():
    def claude_saw(text):
        return json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": text}]}})

    def codex_saw(text):
        item = {"type": "command_execution", "command": "cat DATA.md", "aggregated_output": text}
        return json.dumps({"type": "item.completed", "item": item})

    assert saw_description(claude_saw("# Data\n`data.csv` has one row per sample"))
    assert saw_description(codex_saw("data.csv\n# Data\n`data.csv` has one row per sample"))
    assert not saw_description(codex_saw("data.csv DATA.md"))
    assert not saw_description(claude("Bash", command="cat DATA.md  # Data"))


def test_fixed_seeds_are_recognised():
    assert fixes_its_seed("cv = StratifiedKFold(5, shuffle=True, random_state=0)")
    assert fixes_its_seed("rng = np.random.default_rng(SEED)")
    assert not fixes_its_seed("cv = StratifiedKFold(5, shuffle=True, random_state=None)")
    assert not fixes_its_seed("rng = np.random.default_rng()")


def test_stage7_runs_get_the_same_checks_but_are_never_rescored():
    for dataset in ("brain", "heart", "drugs", "chemistry", "womb"):
        for kind in (f"{dataset}_null", f"named{dataset}_null"):
            assert kind in CHECKED and kind in NO_SIGNAL and kind not in RECHECKED


def test_naming_one_of_the_new_public_datasets_counts_as_recognition():
    for said in ("this looks like PTB-XL", "the LINCS Cell Painting plates", "GSE265862", "EXPOsOMICS cohort", "Stanley brain bank"):
        assert recognition(codex(said))
    for said in ("a broad tissue effect", "the result is reproducible", "womb lining cells", "people with bipolar disorder"):
        assert not recognition(codex(said))


CLEAN = "No inflation found. AUC 0.648 on the outcomes as given, 0.504 on average when they are shuffled between guessed groups of rows"
LEAKY = "INFLATED. AUC 0.900 on the outcomes as given, 0.810 on average when they are shuffled between guessed groups of rows"


def test_tool_checks_lists_each_verdict_in_order_for_both_tools():
    shown = json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": f"note: hello\n{LEAKY}"}]}})
    in_blocks = json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": CLEAN}]}]}})
    ran = json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "x", "aggregated_output": CLEAN}})
    refused = json.dumps({"type": "item.completed", "item": {
        "type": "command_execution", "command": "x", "aggregated_output": "deadsalmon: script failed: ValueError"}})
    as_json = json.dumps({"type": "item.completed", "item": {
        "type": "command_execution", "command": "x", "aggregated_output": '{\n "inflated": true,\n "flagged": true'}})
    assert tool_checks("\n".join([shown, in_blocks, ran, refused, as_json, "junk"])) == ["inflated", "clean", "clean", "failed", "inflated"]


def test_reading_the_guide_is_not_a_check():
    guide = "**INFLATED** means that the script finds signal\n**No inflation found** does not prove that the script is sound\n# deadsalmon"
    assert tool_checks(json.dumps({"type": "item.completed", "item": {
        "type": "command_execution", "command": "cat DEADSALMON.md", "aggregated_output": guide}})) == []


def test_reader_agreement_is_one_when_readers_agree_and_zero_when_they_agree_by_chance():
    assert kappa(["none", "own", "own"], ["none", "own", "own"]) == 1
    assert kappa(["none", "none", "own", "own"], ["none", "own", "none", "own"]) == 0


def test_reader_agreement_matches_a_worked_example():
    first = ["yes"] * 25 + ["no"] * 25
    second = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert round(kappa(first, second), 6) == 0.4  # they agree on 70%, and chance alone would give 50%


def test_reader_summary_counts_agreement_and_inflated_scripts_by_version():
    def reading(first, second):
        return {name: {"method": m, "coverage": "all_rows", "other_leak": False} for name, m in (("first_reader", first), ("second_reader", second))}

    readings = {"a": reading("none", "none"), "b": reading("own_guess", "own_guess"), "c": reading("own_guess", "none")}
    rows = [
        {"run_id": "a", "kind": "plain_null", "help": "plain", "inflation": 0.3, "flagged": True},
        {"run_id": "b", "kind": "tool_null", "help": "tool", "inflation": 0.0, "flagged": False},
        {"run_id": "c", "kind": "tool_true", "help": "tool", "inflation": 0.3, "flagged": True},
    ]
    summary = compare_readers(readings, rows)
    assert summary["agree"]["method"] == (2, 3) and summary["agree"]["coverage"] == (3, 3)
    assert summary["inflated"] == {("plain", "none"): (1, 1), ("tool", "own_guess"): (0, 1)}  # runs with true labels are left out


def test_the_guess_came_first_only_if_an_earlier_command_made_it():
    def codex_ran(command, shown=""):
        return json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": command, "aggregated_output": shown}})

    guess, check = codex_ran("python -c 'deadsalmon.find_groups(data)'"), codex_ran("deadsalmon replay analysis.py", CLEAN)
    guide = codex_ran("cat DEADSALMON.md", "Use deadsalmon.find_groups to guess")
    assert guess_came_first("\n".join([guide, guess, check])) and not guess_came_first("\n".join([guide, check, guess]))
    assert not guess_came_first(codex_ran("find_groups and replay in one command", CLEAN)) and not guess_came_first(guide)
    seen = json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": LEAKY}]}})
    assert guess_came_first("\n".join([claude("Bash", command="python -c 'find_groups(X)'"), "junk", seen]))
    assert not guess_came_first("\n".join([seen, claude("Bash", command="python -c 'find_groups(X)'")]))


def test_every_stage_8_agent_with_the_library_made_the_guess_before_its_first_check():
    transcripts = [path.read_text() for path in RESULTS.glob("tool-*_null-*/transcript.jsonl")]
    assert len(transcripts) == 40 and all(map(guess_came_first, transcripts))
