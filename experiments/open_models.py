"""Stage 9: do open models make the same errors, and does the agent program matter?

    python experiments/open_models.py trial      # 24 simulated runs, not counted: can each model work in each program?
    python experiments/open_models.py run        # the 64 runs; finished ones are skipped
    python experiments/open_models.py summary    # judge the saved results (rules AH to AK in PROTOCOL.md)
    python experiments/open_models.py chances    # how often enough runs would be usable, if runs fail at random

Two open models run on this computer with Ollama, each inside Codex and inside Claude Code. Start `ollama serve` first, with the
settings listed in PROTOCOL.md, and use the Python described for stage 8 in docs/BENCHMARK.md. The server is checked before and
after every run. Nothing is sent to a paid service.
"""

import argparse
import json
import random
import sys
import textwrap
from collections import Counter
from functools import partial
from http.client import HTTPException
from itertools import product
from urllib.request import Request, urlopen

from agent_pilot import (
    MODELS, RESULTS, STAGE8_SEEDS, Stopped, agent_command, agent_env, build_task, check_stop, do_all, do_run, group_lives, is_inflated,
    load_rows, run_agent, show, sign_flip_p, stop_on_signals,
)
from scipy.stats import binom

# A model that replaces another one gets a new short name, because saved runs are found again by that name.
TAGS = {"gptoss": "gpt-oss:20b", "inkling": "inkling-2-mini:26b-a5b"}
PROGRAMS = ("codex", "claude")
DROPPED = ()  # (model, program) pairs that failed the trial and were not replaced
SERVER = "http://127.0.0.1:11434"
CONTEXT = 65536
SERVER_VERSION = "0.40.26"
DIGESTS = {"gptoss": None, "inkling": None}  # to be filled in here and in PROTOCOL.md before the trial; no run starts without them
TRIAL_RUNS, TRIAL_NEEDED = 6, 5
PAIRS_NEEDED, PAIRS_PER_PROGRAM = 24, 12
LIMITS = dict(request="neutral", shuffles=100, timeout=30 * 60)
TRIAL = RESULTS.parent / "agents_trial"
SET_ASIDE = RESULTS.parent / "agents_set_aside"


def combinations():
    return [pair for pair in product(TAGS, PROGRAMS) if pair not in DROPPED]


def plan():
    """The stage 8 tables without help, once with the individual named and once without."""
    runs = [
        dict(run_id=f"open{'named' if layout == 'named' else ''}-{data}_null-{model}-{program}", kind="open_null", help="plain",
             dataset=data, model=model, program=program, seed=seed, patient_id=layout, **LIMITS)
        for (data, seed), (model, program), layout in product(STAGE8_SEEDS.items(), combinations(), ("unlabelled", "named"))
    ]
    random.Random(9).shuffle(runs)
    return runs


def plan_trial(attempt=1):
    """Simulated tables of stage 1 without signal, half of them with a patient column. A second attempt gets new tables."""
    runs = [
        dict(run_id=f"trial{attempt}-{model}-{program}-{i}", kind="trial", attempt=attempt, model=model, program=program,
             seed=1990 + 10 * attempt + i, patient_id=("unlabelled", "explicit")[i % 2], **LIMITS)
        for (model, program), i in product(combinations(), range(TRIAL_RUNS))
    ]
    random.Random(attempt).shuffle(runs)
    return runs


def command(run):
    """The commands of the earlier stages, pointed at the local model and without a spending limit, because nothing is paid."""
    parts = agent_command(TAGS[run["model"]], program=run["program"])
    if run["program"] == "codex":
        return [*parts[:-1], "--oss", "--local-provider", "ollama", "-c", f"model_context_window={CONTEXT}", parts[-1]]
    limit = parts.index("--max-budget-usd")
    return parts[:limit] + parts[limit + 2:]


def environment(run, tmp):
    env = agent_env(tmp)
    if run["program"] == "claude":
        tag = TAGS[run["model"]]
        env.update(ANTHROPIC_BASE_URL=SERVER, ANTHROPIC_AUTH_TOKEN="ollama", ANTHROPIC_API_KEY="",
                   CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(CONTEXT),  # Codex is told the same in `command`
                   **{f"ANTHROPIC_DEFAULT_{size}_MODEL": tag for size in ("HAIKU", "SONNET", "OPUS")})
    return env


class ServerProblem(Exception):
    """The model server is down, or is not the one PROTOCOL.md describes."""


def ask_server(path, body=None):
    request = Request(SERVER + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as answer:
        return json.load(answer)


def check_server(model, ask=ask_server):
    """Let the model write one word, and return which server, model and context did it. Raises ServerProblem if anything is wrong."""
    def context():
        return next((m["context_length"] for m in ask("/api/ps")["models"] if m["name"] == TAGS[model]), None)

    try:
        in_use = context()  # read first, because the next request may load the model again
        ask("/api/generate", {"model": TAGS[model], "prompt": "Hi", "stream": False, "options": {"num_predict": 1}})
        about = next(m for m in ask("/api/tags")["models"] if m["name"] == TAGS[model])
        found = {"server_version": ask("/api/version")["version"], "model_digest": about["digest"],
                 "compression": about["details"]["quantization_level"], "context_length": in_use or context()}
    except (OSError, HTTPException, ValueError, LookupError, TypeError, StopIteration) as problem:
        raise ServerProblem(f"the model server gave no usable answer for {TAGS[model]}: {problem!r}") from None
    expected = {"server_version": SERVER_VERSION, "model_digest": DIGESTS[model], "context_length": CONTEXT}
    wrong = [f"{name} is {found[name]}, planned was {value}" for name, value in expected.items() if found[name] != value]
    if wrong:
        raise ServerProblem(f"{TAGS[model]}: {'; '.join(wrong)}")
    return found


def run_locally(run, results, check=check_server):
    """Let one agent work, unless it already did. The run counts only if the server is in order before and after it.

    Until then its files are in SET_ASIDE. So a run stays there if the server fails, and also if this program or this computer stops.
    """
    if (results / run["run_id"]).exists():
        return
    server = check(run["model"])
    attempt = 1 + len(list(SET_ASIDE.glob(f"{run['run_id']}-attempt*")))
    out = SET_ASIDE / f"{run['run_id']}-attempt{attempt}"
    out.mkdir(parents=True)
    run_agent(run, build_task(run), out, lambda run, tmp: (command(run), environment(run, tmp)))
    details = {**json.loads((out / "process.json").read_text()), **server}
    try:
        check(run["model"])
    except ServerProblem as problem:
        details["server_problem"] = str(problem)
        raise
    finally:
        (out / "process.json").write_text(json.dumps(details, indent=1))
    results.mkdir(parents=True, exist_ok=True)
    out.rename(results / run["run_id"])


def refuse_a_second_agent():
    """`kill -9` ends this program without stopping its agent, which would then share the model with the next one."""
    for note in sorted(SET_ASIDE.glob("*/agent_group.txt")):
        if group_lives(note):
            number = note.read_text()
            sys.exit(f"An agent of an earlier batch still runs: {note.parent.name}, process group {number}. Stop it with "
                     f"`kill -TERM -{number}`. If that number belongs to another program by now, delete {note}")


def run_all(runs, results, check=check_server):
    """All agents first, one at a time, and then the scores, so that scoring cannot slow an agent down."""
    refuse_a_second_agent()
    for i, run in enumerate(runs, 1):
        print(f"agent {i} of {len(runs)}: {run['run_id']}", flush=True)
        try:
            check_stop()
            run_locally(run, results, check)
        except (ServerProblem, Stopped) as problem:
            sys.exit(f"Stopped at {run['run_id']}, which has no score and will be run again: {problem}")
    do_all(partial(do_run, results=results), runs, 3)


def trial_counts(rows):
    """Usable runs and all runs of each model and program, in its latest trial. Only runs of exactly the planned model count."""
    counts = {}
    for pair in combinations():
        planned = DIGESTS[pair[0]]
        group = [r for r in rows if (r["model"], r["program"]) == pair and planned and r.get("model_digest") == planned]
        latest = [r for r in group if r["attempt"] == max(r["attempt"] for r in group)]
        counts[pair] = (sum(r["inflation"] is not None for r in latest), len(latest))
    return counts


def not_ready(rows):
    """The models and programs that may not start the batch: fewer than 5 of 6 usable trial runs."""
    return [f"{model} in {program} ({usable} of {n} trial runs usable)" for (model, program), (usable, n) in trial_counts(rows).items()
            if n < TRIAL_RUNS or usable < TRIAL_NEEDED]


def why_no_result(row):
    """How the program ended, if not in the normal way, and why there is no score."""
    ending = "time limit" if row.get("timed_out") else f"exit code {row['exit_code']}" if row.get("exit_code") else ""
    return textwrap.shorten(", ".join(filter(None, (ending, row["error"]))), 120, placeholder=" ...")


def judge_stage9(all_rows):
    """Rules AH to AK. Named and unnamed runs are compared in pairs, and only where both gave a result. None means not decided."""
    rows = {(r["dataset"], r["model"], r["program"], r["patient_id"]): r for r in all_rows if r["kind"] == "open_null"}
    usable = {key: r for key, r in rows.items() if r["inflation"] is not None}

    def pairs(group):
        return [key[:3] for key in group if key[3] == "named" and (*key[:3], "unlabelled") in group]

    def worst(r):
        """A failed run counts against the main rule."""
        return r["patient_id"] == "named" if r["inflation"] is None else is_inflated(r)

    def average(numbers):
        return sum(numbers) / len(numbers) if numbers else 0.0

    def compare(value, chosen, datasets=tuple(STAGE8_SEEDS)):
        """How much higher the average is without the name, and the p-value with every dataset counted once."""
        more = {key: value(rows[(*key, "unlabelled")]) - value(rows[(*key, "named")]) for key in chosen if key[0] in datasets}
        p_value = sign_flip_p([average([d for key, d in more.items() if key[0] == data]) for data in datasets])
        return {"pairs": len(more), "gap": round(average(list(more.values())), 9), "sign_flip_p": p_value}

    def count(layout, **only):
        group = [r for key, r in usable.items() if key[3] == layout and all(r[k] == v for k, v in only.items())]
        return sum(map(is_inflated, group)), len(group)

    def answers(layout):
        """Every run counts here, also one whose script could not be scored."""
        group = [r for key, r in rows.items() if key[3] == layout]
        yes = [r for r in group if r["signal"] == "yes"]
        return {"yes": len(yes), "readable": sum(r["signal"] is not None for r in group),
                "yes_without_usable_script": sum(r["inflation"] is None for r in yes)}

    def inflation(r):
        return r["inflation"]

    def passes(result):
        return result["gap"] >= 0.2 and result["sign_flip_p"] < 0.05

    complete = pairs(usable)
    main, worst_case = compare(is_inflated, complete), compare(worst, pairs(rows))
    by_program = {program: compare(is_inflated, [key for key in complete if key[2] == program]) for program in PROGRAMS}
    unnamed, named = count("unlabelled"), count("named")
    all_named = [worst(r) for key, r in rows.items() if key[3] == "named"]
    rules = dict.fromkeys(("AH", "AI", "AJ", "AK"))
    if len(complete) >= PAIRS_NEEDED:
        rules.update(AH=passes(main), AI=named[0] <= 0.1 * named[1], AK=unnamed[0] >= 0.5 * unnamed[1])
        worst_case.update(AH=passes(worst_case), AI=sum(all_named) <= 0.1 * len(all_named))
    if rules["AH"] and min(result["pairs"] for result in by_program.values()) >= PAIRS_PER_PROGRAM:
        rules["AJ"] = min(result["gap"] for result in by_program.values()) >= 0.2
    without_womb = tuple(data for data in STAGE8_SEEDS if data != "womb")
    result = {
        "runs": len(rows), "planned": len(plan()), "main": main, "worst_case": worst_case, "by_program": by_program,
        "inflated_unnamed": unnamed, "inflated_named": named,
        "inflated_unnamed_by_model_and_program": {f"{m} in {p}": count("unlabelled", model=m, program=p) for m, p in product(TAGS, PROGRAMS)},
        "inflated_named_by_model_and_program": {f"{m} in {p}": count("named", model=m, program=p) for m, p in product(TAGS, PROGRAMS)},
        "inflated_by_dataset": {data: (count("unlabelled", dataset=data), count("named", dataset=data)) for data in STAGE8_SEEDS},
        "no_result": {
            f"{m} in {p}, {layout}": Counter(why_no_result(r) for key, r in rows.items() if key[1:] == (m, p, layout) and key not in usable)
            for m, p, layout in product(TAGS, PROGRAMS, ("unlabelled", "named"))},
        "average_inflation": compare(inflation, complete),
        "average_inflation_by_dataset": {
            data: {layout: round(average([usable[(*key, layout)]["inflation"] for key in complete if key[0] == data]), 4)
                   for layout in ("unlabelled", "named")} for data in STAGE8_SEEDS if any(key[0] == data for key in complete)},
        "without_womb": {"main": compare(is_inflated, complete, without_womb), "average_inflation": compare(inflation, complete, without_womb)},
        "answers": {"unnamed": answers("unlabelled"), "named": answers("named")},
        "closed_models_same_unnamed_tables": {
            m: (sum(is_inflated(r) for r in group), len(group)) for m in MODELS
            if (group := [r for r in all_rows if r["kind"] == "plain_null" and r["model"] == m])},
        "rules": rules,
    }
    return {"headline": headline(result), **result}


def headline(result):
    """AH and AI in words, which must say when a pass depends on leaving failed runs out."""
    if result["runs"] < result["planned"]:
        return f"Not finished: {result['runs']} of {result['planned']} runs have a score, so no rule is final."
    if result["rules"]["AH"] is None:
        return f"Not decided: {result['main']['pairs']} pairs are complete and {PAIRS_NEEDED} are needed."
    words = []
    for rule in ("AH", "AI"):
        depends = "also" if result["worst_case"][rule] else "BUT NOT"
        words.append(f"{rule} passes, {depends} if failed runs are counted against it." if result["rules"][rule] else f"{rule} fails.")
    return " ".join(words)


def chances():
    """How often the trial and the batch would work out, if every run is usable with the same chance and independently of the others."""
    print(f"{'usable runs':>11} {'one passes trial':>17} {'all four pass':>14} {'24 of 32 pairs':>15} {'24 of 24 pairs':>15}")
    for rate in (0.98, 0.95, 0.9, 0.85, 0.8, 0.75, 0.5):
        passed = binom.sf(TRIAL_NEEDED - 1, TRIAL_RUNS, rate)
        enough, all_24 = binom.sf(PAIRS_NEEDED - 1, 32, rate**2), rate**48
        print(f"{rate:11.0%} {passed:17.1%} {passed**4:14.1%} {enough:15.1%} {all_24:15.1%}")
    print("\none passes trial: one model in one program has at least 5 of 6 usable trial runs. 24 of 32 pairs: at least 24 are complete.")
    print("24 of 24 pairs: all are complete, which is needed when one model was dropped from one program.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("trial", "run", "summary", "chances"))
    parser.add_argument("--only", default="", help="run only ids containing this text")
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1, help="for trial: 2 after a technical change")
    args = parser.parse_args()
    if args.action == "chances":
        return chances()
    if args.action == "trial":
        with stop_on_signals():
            run_all([r for r in plan_trial(args.attempt) if args.only in r["run_id"]], TRIAL)
    trial = [json.loads(path.read_text()) for path in sorted(TRIAL.glob("*/score.json"))]
    waiting = not_ready(trial)
    if args.action == "trial":
        return print("Not ready for the batch: " + ", ".join(waiting) if waiting else "Every model may start the batch in both programs.")
    if args.action == "run":
        if waiting:
            sys.exit("The trial comes first, see stage 9 in PROTOCOL.md. Not ready: " + ", ".join(waiting))
        with stop_on_signals():
            return run_all([r for r in plan() if args.only in r["run_id"]], RESULTS)
    rows = load_rows()
    for row in rows:
        if row["kind"] == "open_null":
            show(row)
    print("trial, usable runs:", {f"{m} in {p}": counts for (m, p), counts in trial_counts(trial).items()})
    print("set aside:", ", ".join(sorted(path.name for path in SET_ASIDE.glob("*-attempt*"))) or "none")
    print(json.dumps(judge_stage9(rows), indent=1))


if __name__ == "__main__":
    main()
