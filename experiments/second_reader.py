"""A kit with which one person can check how the agents' scripts were classified. No person has done this yet.

    python experiments/second_reader.py make                 # writes results/second_reader/scripts/ and an empty answers.csv
    python experiments/second_reader.py score answers.csv    # compares a filled-in file with the saved readings and the replay

`make` draws 60 of the 219 scored no-signal scripts on real data in which nothing in the table names the individual (stages 3, 7 and 8).
The first readings of these were made by an AI model (Claude). The draw is stratified by model size, by help given to the agent, and by
what the first reading says about related rows. PLAN has the number per stratum. Within a stratum every script has the same chance.
A script stands for (scripts in its stratum) / (scripts drawn from it) scripts, and `score` uses these weights to estimate totals.

The draw comes from hashes of the run names, so it is the same on every computer. No file links the neutral names to the runs: `score`
draws again and stops if the scripts on disk are not the drawn ones. The steps for the reader are in docs/SECOND_READER.md.

The first readings ask whether a script groups related rows in any way. The rule for the person is stricter: exact copies do not count. One of
the 219 scripts, `advice-chemistry_null-luna`, groups only exact copies and was read as grouping. It was not drawn.
"""

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_pilot import RESULTS  # noqa: E402
from extra_tables import SMALL, wilson  # noqa: E402

KIT = RESULTS.parent / "second_reader"
SAMPLING = "SAMPLING_open_only_after_you_finish.txt"
SEED = "second reader 1"
STAGES = ("3", "7", "8")
# (model size, help, first reading): scripts to draw. With help, every first reading says "groups".
PLAN = {
    ("smaller", "no help", "does not group"): 18, ("larger", "no help", "does not group"): 3,
    ("smaller", "no help", "groups"): 7, ("larger", "no help", "groups"): 16,
    ("smaller", "warning", "groups"): 4, ("larger", "warning", "groups"): 4,
    ("smaller", "library", "groups"): 4, ("larger", "library", "groups"): 4,
}
HELP = {"": "no help", "plain": "no help", "advice": "warning", "tool": "library"}
COLUMNS = ("script", "a_keeps_related_rows_together", "b_outcome_used_outside_folds", "c_auc_too_high_by_0.05", "note")
QUESTIONS = COLUMNS[1:4]
ANSWERS = ("yes", "no", "cannot tell")
LIMIT = 0.8  # kappa for question (a), fixed before any person read a script
HINTS = re.compile(r"claude|haiku|sonnet|\bopus|\bgpt|codex|\bastra\b|\bluna\b|anthropic|openai|_null\b|_true\b|/Users/|/home/", re.IGNORECASE)


def population(path=RESULTS.parent / "runs.csv"):
    """The scored no-signal runs on real data with hidden individuals that have a first reading."""
    with open(path, newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["stage"] in STAGES and r["has_signal"] == "False" and r["inflation"]
                and r["id_shown"] == "unlabelled"]
    for r in rows:
        r["reading"] = "yes" if r["groups_related_rows"] == "True" else "no"
        r["stratum"] = ("smaller" if r["model"] in SMALL else "larger", HELP[r["help"]], "groups" if r["reading"] == "yes" else "does not group")
        r["replay"] = "inflated" if r["inflated"] == "True" else "not inflated"
    return rows


def other_leaks():
    """Stage 8 only: whether the first AI reader saw a leak of another kind than related rows. This is close to question (b)."""
    readings = json.loads((RESULTS / "stage8_readings.json").read_text())
    return {run_id: "yes" if r["first_reader"]["other_leak"] else "no" for run_id, r in readings.items()}


def in_random_order(rows, purpose):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{SEED}/{purpose}/{r['run_id']}".encode()).hexdigest())


def draw(rows):
    """The sample, with a neutral name and a weight for each script."""
    drawn = []
    for stratum, wanted in PLAN.items():
        part = [r for r in rows if r["stratum"] == stratum]
        drawn += [{**r, "weight": len(part) / wanted} for r in in_random_order(part, "draw")[:wanted]]
    return [{**r, "script": f"script_{i:02d}.py"} for i, r in enumerate(in_random_order(drawn, "name"), 1)]


def script_of(row):
    return (RESULTS / row["run_id"] / "analysis.py").read_text()


def read_answers(path):
    """The rows of an answers file. Excel saves a semicolon instead of a comma in many countries."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return list(csv.DictReader(text.splitlines(), delimiter=";" if ";" in text.partition("\n")[0] else ","))


def sampling_note(rows):
    sizes = Counter(r["stratum"] for r in rows)
    lines = ["How the scripts were drawn (experiments/second_reader.py). This would influence a reader, so read it after you finish.", "",
             f"{'model':8} {'help':8} {'first reading':15} {'scripts':>7} {'drawn':>6} {'weight':>7}"]
    lines += [f"{size:8} {arm:8} {reading:15} {sizes[size, arm, reading]:7} {n:6} {sizes[size, arm, reading] / n:7.2f}"
              for (size, arm, reading), n in PLAN.items()]
    lines += [f"{'all':33} {len(rows):7} {sum(PLAN.values()):6}", "",
              "Each drawn script stands for as many scripts as its weight. Scripts that do not group related rows were drawn more often",
              "than they occur, because agreement cannot be judged from a few of them. One run without a score was left out.", ""]
    return "\n".join(lines)


def make(folder=KIT):
    """Write the scripts, an empty answers file and the sampling note. Answers that someone filled in are never overwritten."""
    folder, rows = Path(folder), population()
    answers = folder / "answers.csv"
    if answers.exists() and any((r.get(q) or "").strip() for r in read_answers(answers) for q in COLUMNS[1:]):
        sys.exit(f"{answers.name} already holds answers. Move it away first.")
    drawn = draw(rows)
    for r in drawn:
        if found := HINTS.search(script_of(r)):
            sys.exit(f"{r['run_id']} gives itself away: {found.group()!r}")
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    for old in (folder / "scripts").glob("script_*.py"):
        old.unlink()
    for r in drawn:
        (folder / "scripts" / r["script"]).write_text(script_of(r))
    with open(answers, "w", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerows([COLUMNS, *([r["script"], *[""] * (len(COLUMNS) - 1)] for r in drawn)])
    (folder / SAMPLING).write_text(sampling_note(rows))
    return drawn


def check_answers(answers, drawn):
    """What is wrong with an answers file, in words. Tidies the answers on the way."""
    if not answers or not set(COLUMNS[:4]) <= set(answers[0]):
        return [f"the file needs the columns {', '.join(COLUMNS)}"]
    problems, names = [], Counter((r["script"] or "").strip() for r in answers)
    expected = [r["script"] for r in drawn]
    problems += [f"{name} is missing" for name in expected if name not in names]
    problems += [f"{name or 'an empty name'} is not in the kit" for name in names if name not in expected]
    problems += [f"{name} is there {n} times" for name, n in names.items() if n > 1]
    for r in answers:
        r["script"] = (r["script"] or "").strip()
        for q in QUESTIONS:
            r[q] = " ".join((r[q] or "").lower().split())
            if r[q] not in ANSWERS:
                problems.append(f"{r['script']}, {q}: {r[q] or 'empty'!r} should be yes, no or cannot tell")
    return problems


def kappa(first, second, weights):
    """Cohen's kappa with weights. With equal weights it is the usual one, as in agent_checks.py."""
    first, second, share = np.asarray(first), np.asarray(second), np.asarray(weights) / np.sum(weights)
    agree = share[first == second].sum()
    by_chance = sum(share[first == label].sum() * share[second == label].sum() for label in np.unique(first))
    return float((agree - by_chance) / (1 - by_chance)) if by_chance < 1 else 1.0


def kappa_interval(pairs, weighted, draws=5000):
    """95% bootstrap interval. Scripts are drawn again within each stratum, as they were for the kit."""
    rng, strata = np.random.default_rng(0), np.array([" ".join(p["stratum"]) for p in pairs])
    first, second = (np.array([p[key] for p in pairs]) for key in ("reading", QUESTIONS[0]))
    weights = np.array([p["weight"] if weighted else 1.0 for p in pairs])
    places = [np.flatnonzero(strata == name) for name in np.unique(strata)]
    picks = (np.concatenate([rng.choice(place, len(place)) for place in places]) for _ in range(draws))
    return np.quantile([kappa(first[i], second[i], weights[i]) for i in picks], (0.025, 0.975))


def report(answers, drawn):
    """All results as text. "Cannot tell" never counts as agreement, because the first readings only say yes or no."""
    given = {r["script"]: r for r in answers}
    pairs = [{**r, **{q: given[r["script"]][q] for q in QUESTIONS}, "note": given[r["script"]].get("note") or ""} for r in drawn]
    a, b, c = QUESTIONS
    lines, total = [], sum(p["weight"] for p in pairs)
    say = lines.append
    count = lambda q, answer, part=pairs: sum(p[q] == answer for p in part)  # noqa: E731
    share = lambda test: sum(p["weight"] for p in pairs if test(p)) / total  # noqa: E731

    say(f"(a) Does the script look for related rows and keep them together? {len(pairs)} scripts, the person against the first reading by an AI model")
    say(f"  {'first reading':15} " + " ".join(f"{answer:>12}" for answer in ANSWERS))
    for reading in ("yes", "no"):
        say(f"  {reading:15} " + " ".join(f"{count(a, answer, [p for p in pairs if p['reading'] == reading]):12}" for answer in ANSWERS))
    same = sum(p[a] == p["reading"] for p in pairs)
    say("  same answer: {} of {} ({:.0%}, 95% interval {:.0%} to {:.0%})".format(same, len(pairs), same / len(pairs), *wilson(same, len(pairs))))
    plain = kappa([p["reading"] for p in pairs], [p[a] for p in pairs], [1] * len(pairs))
    say("  Cohen's kappa in the sample: {:.2f} (95% bootstrap interval {:.2f} to {:.2f})".format(plain, *kappa_interval(pairs, weighted=False)))
    weighted = kappa([p["reading"] for p in pairs], [p[a] for p in pairs], [p["weight"] for p in pairs])
    say("  estimated kappa for all {:.0f} scripts: {:.2f} ({:.2f} to {:.2f})".format(total, weighted, *kappa_interval(pairs, weighted=True)))
    if same == len(pairs):
        say("  With full agreement the bootstrap gives 1 to 1, which says nothing. Use the interval for the same answer.")
    say(f"  limit fixed beforehand, kappa in the sample of at least {LIMIT}: "
        + ("reached" if plain >= LIMIT else "NOT reached, so two people must read all scripts again"))
    say(f"  estimated share of all scripts that keep related rows together: person {share(lambda p: p[a] == 'yes'):.0%}, first reading"
        f" {share(lambda p: p['reading'] == 'yes'):.0%}")

    leaks = other_leaks()
    read = [p for p in pairs if p["run_id"] in leaks]
    say("\n(b) Is the outcome used outside the folds? No limit was set.")
    say("  person: " + ", ".join(f"{answer} {count(b, answer)}" for answer in ANSWERS))
    say(f"  same answer as the first reading in {sum(p[b] == leaks[p['run_id']] for p in read)} of the {len(read)} scripts from stage 8."
        " It asked for any other leak, not for exactly this. Stages 3 and 7 have no such reading.")

    say("\n(c) Is the AUC too high by 0.05 or more? The person, who only read the script, against the replay, which ran it")
    say(f"  {'replay':15} " + " ".join(f"{answer:>12}" for answer in ANSWERS))
    for replay in ("inflated", "not inflated"):
        say(f"  {replay:15} " + " ".join(f"{count(c, answer, [p for p in pairs if p['replay'] == replay]):12}" for answer in ANSWERS))
    say(f"  The same as estimated shares of all {total:.0f} scripts")
    for replay in ("inflated", "not inflated"):
        say(f"  {replay:15} " + " ".join(f"{share(lambda p, r=replay, x=answer: p['replay'] == r and p[c] == x):12.0%}" for answer in ANSWERS))

    say("\nDisagreements")
    for p in pairs:
        note = f"   note: {p['note']}" if p["note"] else ""
        if p[a] != p["reading"]:
            say(f"  (a) {p['script']} {p['run_id']}: person {p[a]}, first reading {p['reading']}{note}")
        if p[b] != leaks.get(p["run_id"], p[b]):
            say(f"  (b) {p['script']} {p['run_id']}: person {p[b]}, first reading {leaks[p['run_id']]}{note}")
        if p[c] != ("yes" if p["replay"] == "inflated" else "no"):
            say(f"  (c) {p['script']} {p['run_id']}: person {p[c]}, replay {p['replay']} ({float(p['inflation']):+.3f} with the first shuffles){note}")
    return "\n".join(lines) + "\n"


def score(path, folder=KIT):
    drawn = draw(population())
    changed = [r["script"] for r in drawn if not (file := Path(folder) / "scripts" / r["script"]).exists() or file.read_text() != script_of(r)]
    if changed:
        sys.exit(f"The scripts in the kit are not the ones drawn now, so the answers cannot be matched: {', '.join(changed[:5])}")
    answers = read_answers(path)
    if problems := check_answers(answers, drawn):
        sys.exit("Nothing was scored. Please correct the file:\n  " + "\n  ".join(problems))
    return report(answers, drawn)


def main():
    if sys.argv[1:] == ["make"]:
        print(f"{len(make())} scripts and an empty answers.csv are in results/second_reader")
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        print(score(sys.argv[2]), end="")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
