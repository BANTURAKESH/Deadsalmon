"""The kit for a human reader. All answers here are made up by the tests. No person has read the scripts yet."""

import csv
import re

import agent_checks
import numpy as np
import pytest
import second_reader
from second_reader import COLUMNS, HINTS, KIT, PLAN, QUESTIONS, SAMPLING, draw, kappa, make, population, read_answers, score, script_of

A, B, C = QUESTIONS
DRAWN = draw(population())


def made_up(path, change=lambda row, answers: None, delimiter=","):
    """An answers file that repeats the first readings and the replay, except for what `change` does to it."""
    rows = []
    for r in DRAWN:
        answers = {"script": r["script"], A: r["reading"], B: "no", C: "yes" if r["replay"] == "inflated" else "no", "note": ""}
        change(r, answers)
        rows.append(answers)
    with open(path, "w", newline="") as file:
        table = csv.DictWriter(file, COLUMNS, delimiter=delimiter)
        table.writeheader()
        table.writerows(rows)
    return path


def test_the_saved_kit_is_the_one_that_is_drawn_now_and_its_answers_are_empty():
    assert sorted(p.name for p in (KIT / "scripts").iterdir()) == [f"script_{i:02d}.py" for i in range(1, 61)]
    assert all((KIT / "scripts" / r["script"]).read_text() == script_of(r) for r in DRAWN)
    answers = read_answers(KIT / "answers.csv")
    assert [r["script"] for r in answers] == [r["script"] for r in DRAWN]
    assert not any(r[column] for r in answers for column in COLUMNS[1:])


def test_nothing_in_the_kit_says_which_run_a_script_comes_from():
    texts = [p.read_text() for p in KIT.rglob("*") if p.is_file() and p.suffix in (".py", ".csv", ".md", ".txt")]
    assert len(texts) >= 63 and not any(HINTS.search(text) for text in texts)
    assert not any(r["run_id"] in text for r in population() for text in texts)


def test_each_stratum_is_drawn_as_planned_and_the_weights_add_up_to_all_scripts():
    rows = population()
    assert {r["stratum"] for r in rows} == set(PLAN)
    for stratum, wanted in PLAN.items():
        part = [r for r in DRAWN if r["stratum"] == stratum]
        assert len({r["run_id"] for r in part}) == wanted
        assert sum(r["weight"] for r in part) == pytest.approx(sum(r["stratum"] == stratum for r in rows))
    assert sum(r["weight"] for r in DRAWN) == pytest.approx(len(rows))


def test_the_order_of_the_saved_runs_does_not_change_the_draw():
    assert draw(population()[::-1]) == DRAWN


def test_making_the_kit_again_never_overwrites_answers(tmp_path):
    make(tmp_path)
    assert (tmp_path / SAMPLING).exists()
    made_up(tmp_path / "answers.csv")
    before = (tmp_path / "answers.csv").read_text()
    with pytest.raises(SystemExit, match="already holds answers"):
        make(tmp_path)
    assert (tmp_path / "answers.csv").read_text() == before


def test_a_script_that_names_its_model_is_not_given_to_the_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(second_reader, "script_of", lambda row: "# written by Claude\n")
    with pytest.raises(SystemExit, match="gives itself away"):
        make(tmp_path)
    assert not any(tmp_path.iterdir())


def test_kappa_is_the_usual_one_with_equal_weights_and_a_weight_counts_as_that_many_scripts():
    rng = np.random.default_rng(0)
    first, second = (list(rng.choice(["yes", "no"], 40)) for _ in range(2))
    assert kappa(first, second, [1] * 40) == pytest.approx(agent_checks.kappa(first, second))
    assert kappa(["yes", "no", "no"], ["yes", "no", "yes"], [3, 2, 1]) == pytest.approx(
        agent_checks.kappa(["yes"] * 3 + ["no"] * 3, ["yes"] * 3 + ["no"] * 2 + ["yes"]))


def test_full_agreement_reaches_the_limit_and_the_report_warns_about_its_interval(tmp_path):
    text = score(made_up(tmp_path / "made_up_answers.csv"))
    assert "same answer: 60 of 60" in text and "sample: 1.00" in text
    assert ": reached" in text and "says nothing" in text
    assert "(a) script" not in text and "(c) script" not in text


def test_a_reader_who_always_says_yes_does_not_reach_the_limit(tmp_path):
    text = score(made_up(tmp_path / "made_up_answers.csv", lambda r, answers: answers.update({A: "yes"})))
    assert "same answer: 39 of 60" in text and "sample: 0.00" in text
    assert "NOT reached, so two people must read all scripts again" in text
    assert text.count("  (a) script") == 21


def test_cannot_tell_counts_as_disagreement_and_is_listed_with_its_note(tmp_path):
    def unsure(r, answers):
        if r["script"] == "script_07.py":
            answers.update({A: "cannot tell", C: "cannot tell", "note": "made-up doubt"})

    text = score(made_up(tmp_path / "made_up_answers.csv", unsure))
    assert "same answer: 59 of 60" in text
    assert len(re.findall(r"\([ac]\) script_07\.py .*person cannot tell.*made-up doubt", text)) == 2


def test_the_table_for_inflation_counts_what_the_reader_missed(tmp_path):
    text = score(made_up(tmp_path / "made_up_answers.csv", lambda r, answers: answers.update({C: "no"})))
    inflated = sum(r["replay"] == "inflated" for r in DRAWN)
    assert re.search(rf"^  inflated +0 +{inflated} +0$", text, flags=re.M)
    assert re.search(rf"^  not inflated +0 +{60 - inflated} +0$", text, flags=re.M)


def test_a_file_saved_by_excel_with_semicolons_and_capitals_is_read(tmp_path):
    path = made_up(tmp_path / "made_up_answers.csv", lambda r, answers: answers.update({B: " Cannot  Tell "}), delimiter=";")
    path.write_text(path.read_text(), encoding="utf-8-sig")
    assert "cannot tell 60" in score(path)


def test_a_file_with_mistakes_is_not_scored_and_every_mistake_is_named(tmp_path):
    def wrong(r, answers):
        answers.update({"script_01.py": {A: ""}, "script_02.py": {C: "maybe"}, "script_03.py": {"script": "script_04.py"}}.get(r["script"], {}))

    with pytest.raises(SystemExit) as stopped:
        score(made_up(tmp_path / "made_up_answers.csv", wrong))
    said = str(stopped.value)
    assert "Nothing was scored" in said and "script_01.py, " in said and "'maybe'" in said
    assert "script_03.py is missing" in said and "script_04.py is there 2 times" in said


def test_a_file_without_the_answer_columns_is_refused(tmp_path):
    (tmp_path / "made_up_answers.csv").write_text("script,answer\nscript_01.py,yes\n")
    with pytest.raises(SystemExit, match="needs the columns"):
        score(tmp_path / "made_up_answers.csv")


def test_answers_are_not_matched_to_scripts_that_were_changed(tmp_path):
    make(tmp_path)
    (tmp_path / "scripts" / "script_05.py").write_text("print(1)\n")
    with pytest.raises(SystemExit, match="script_05.py"):
        score(made_up(tmp_path / "made_up_answers.csv"), tmp_path)
