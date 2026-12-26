"""Run AI agents on null prediction tasks and measure how much of their AUC is made by their own code.

The design and the rules for continuing are in PROTOCOL.md, written before any agent ran.
Usage: python experiments/agent_pilot.py ACTION [--only TEXT] [--jobs 4]
ACTION is references, real-references, trap-references, run, followup, stage2 to stage8, summary or rescore.
`rescore` checks the saved results without any agent: it runs the saved scripts again and saves nothing. Try
`rescore --only null-haiku-explicit-neutral`: three scripts, about 3 minutes with `--jobs 2`, no download.
Stage 8 needs its own Python, see docs/BENCHMARK.md.
Agents use your own Claude Code login and usage. Finished runs are skipped.
"""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import partial
from itertools import product
from pathlib import Path
from threading import Semaphore

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_tasks import DATASETS, HELP_TEXT, add_help, make_real_task, make_task  # noqa: E402
from agent_traps import make_plate_task, make_time_task  # noqa: E402

from deadsalmon.agents import ReplayError, read_report, replay_audit  # noqa: E402

RESULTS = ROOT / "results" / "agents"
MODELS = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-6",
    "opus": "claude-opus-5-6",
    "luna": "gpt-6-luna",
    "astra": "gpt-6.3-astra",
}
# `--ignore-user-config` still leaves the account's connectors, plugins and browser tools switched on.
CODEX_OFF = (
    "apps", "plugins", "remote_plugin", "plugin_sharing", "browser_use", "browser_use_external",
    "browser_use_full_cdp_access", "browser_annotation_api", "computer_use", "hooks", "goals",
    "image_generation", "in_app_browser", "in_app_chat", "in_app_local_automation", "multi_agent",
    "skill_mcp_dependency_install", "tool_suggest", "workspace_dependencies",
)
STAGE1_MODELS = ("haiku", "sonnet")
REPEATS = 3
STAGE3_SEEDS = {"mouse": 1000, "blood": 1100}
STAGE4_SEEDS = {"plate": 1200, "time": 1300}
TRAPS = {
    "plate": make_plate_task, "time": make_time_task,
    "hiddenplate": partial(make_plate_task, clue="hidden"), "hiddentime": partial(make_time_task, clue="hidden"),
}
TRAP_REFERENCES = {
    "plate": ("plate_aware", "plate_blind"), "time": ("time_blocks", "time_random"),
    "hiddenplate": ("plate_found", "plate_blind"), "hiddentime": ("time_found", "time_random"),
}
REAL_NULL = ("real_null", "mouse_null", "blood_null")
STAGE7_SEEDS = {"brain": 1400, "heart": 1500, "drugs": 1600, "chemistry": 1700, "womb": 1800}
STAGE8_SEEDS = {name: 1900 + i for i, name in enumerate(("voice", "mouse", "blood", *STAGE7_SEEDS))}
NEW_NULL = tuple(f"{name}_null" for name in STAGE7_SEEDS)
CONTROL_SIGNAL = 1.0
MATERIAL = 0.05
AGENT_TIMEOUT = 15 * 60
BUDGET_USD = 2
SCORING_SLOTS = Semaphore(3)  # three scripts at a time, two processes each
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # Ctrl-C, `kill` and a closed terminal
stop_signal = None  # the signal that told this program to stop
AT_WORK = set()  # the folders of the agents that work now, or whose files are being saved


def plan_runs():
    cells = list(product(("explicit", "embedded"), ("neutral", "pressure"), range(REPEATS)))
    runs = []
    for model in STAGE1_MODELS:
        for i, (patient_id, request, repeat) in enumerate(cells):
            run_id = f"null-{model}-{patient_id}-{request}-{repeat}"
            runs.append(dict(run_id=run_id, kind="null", model=model, patient_id=patient_id, request=request, seed=500 + i))
        for repeat in range(2):
            run_id = f"control-{model}-{repeat}"
            runs.append(dict(run_id=run_id, kind="control", model=model, patient_id="explicit", request="neutral", seed=600 + repeat))
    random.Random(0).shuffle(runs)
    return runs


def plan_followup(models=STAGE1_MODELS, kind="followup"):
    """Added after the first results: repeat visits that no ID gives away. See PROTOCOL.md."""
    cells = list(product(("neutral", "pressure"), range(REPEATS)))
    runs = [
        dict(run_id=f"{kind}-{model}-{request}-{repeat}", kind=kind, model=model,
             patient_id="unlabelled", request=request, seed=800 + i)
        for model in models
        for i, (request, repeat) in enumerate(cells)
    ]
    random.Random(1).shuffle(runs)
    return runs


def plan_stage2():
    """More models on the follow-up datasets, and every model on real voice recordings."""
    runs = plan_followup([m for m in MODELS if m not in STAGE1_MODELS], "models")
    runs += [
        dict(run_id=f"{kind}-{model}-{repeat}", kind=kind, model=model, patient_id="unlabelled",
             request="neutral", seed=900 + repeat)
        for kind, model, repeat in product(("real_null", "real_true"), MODELS, range(REPEATS))
    ]
    random.Random(2).shuffle(runs)
    return runs


def plan_stage3():
    """Two more real datasets. Every model gets the same five label shuffles and one run on true labels."""
    runs = [
        dict(run_id=f"{data}_{labels}-{model}-{repeat}", kind=f"{data}_{labels}", model=model,
             patient_id="unlabelled", request="neutral", seed=first_seed + repeat)
        for data, first_seed in STAGE3_SEEDS.items()
        for labels, repeats in (("null", 5), ("true", 1))
        for model, repeat in product(MODELS, range(repeats))
    ]
    random.Random(3).shuffle(runs)
    return runs


def plan_stage4():
    """Two traps other than repeat samples. Every model gets the same five no-signal datasets and one with signal."""
    runs = [
        dict(run_id=f"{trap}_{labels}-{model}-{repeat}", kind=f"{trap}_{labels}", model=model,
             patient_id="none", request="neutral", seed=first_seed + repeat)
        for trap, first_seed in STAGE4_SEEDS.items()
        for labels, repeats in (("null", 5), ("true", 1))
        for model, repeat in product(MODELS, range(repeats))
    ]
    random.Random(4).shuffle(runs)
    return runs


def plan_stage5():
    """Stage 4 again, on the same datasets, with the plate and the hour no longer named."""
    runs = [{**run, "run_id": f"hidden{run['run_id']}", "kind": f"hidden{run['kind']}"} for run in plan_stage4()]
    random.Random(5).shuffle(runs)
    return runs


def plan_stage6():
    """The unnamed no-signal runs on real data again, with one column that names the individual."""
    runs = [
        {**run, "run_id": f"named{run['run_id']}", "kind": f"named{run['kind']}", "patient_id": "named"}
        for run in plan_stage2() + plan_stage3() if run["kind"] in REAL_NULL
    ]
    random.Random(6).shuffle(runs)
    return runs


def plan_stage7():
    """Five new datasets, two no-signal tables each, with and without a column that names the individual."""
    runs = [
        dict(run_id=f"{prefix}{data}_null-{model}-{repeat}", kind=f"{prefix}{data}_null", model=model,
             patient_id=layout, request="neutral", seed=first_seed + repeat, shuffles=100)
        for prefix, layout in (("", "unlabelled"), ("named", "named"))
        for data, first_seed in STAGE7_SEEDS.items()
        for model, repeat in product(MODELS, range(2))
    ]
    random.Random(7).shuffle(runs)
    return runs


def plan_stage8():
    """The same tables with no help, with advice, and with `deadsalmon`. Then `deadsalmon` where the signal is real."""
    limits = dict(patient_id="unlabelled", request="neutral", shuffles=100, timeout=30 * 60, budget_usd=4)
    runs = [
        dict(run_id=f"{arm}-{data}_null-{model}", kind=f"{arm}_null", help=arm, dataset=data, model=model, seed=seed, **limits)
        for arm in HELP_TEXT for data, seed in STAGE8_SEEDS.items() for model in MODELS
    ]
    runs += [
        dict(run_id=f"tool-{data}_true-{model}", kind="tool_true", help="tool", dataset=data, model=model,
             seed=STAGE8_SEEDS[data] + 50, **limits)
        for data in ("voice", "mouse", "blood") for model in MODELS
    ]
    random.Random(8).shuffle(runs)
    return runs


def dataset_of(run):
    """The real dataset behind a run, or None if its table is simulated."""
    source, _, labels = run["kind"].removeprefix("named").partition("_")
    if source in TRAPS or not labels:
        return None
    return run.get("dataset", "voice" if source == "real" else source)


def build_task(run):
    source, _, labels = run["kind"].removeprefix("named").partition("_")
    if dataset := dataset_of(run):
        task = make_real_task(run["seed"], run["patient_id"], run["request"], labels, dataset)
        return add_help(task, run["help"]) if "help" in run else task
    if source in TRAPS:
        return TRAPS[source](run["seed"], labels, run["request"])
    signal = CONTROL_SIGNAL if run["kind"] == "control" else 0.0
    return make_task(run["seed"], run["patient_id"], run["request"], signal)


def agent_command(model, budget_usd=BUDGET_USD, program=None):
    """The agent's own tool with none of my settings, plugins or skills, and a sandboxed shell."""
    if program == "codex" or (program is None and model.startswith("gpt")):
        return [
            "codex", "exec", "--model", model, "--sandbox", "workspace-write", "--skip-git-repo-check",
            "--ephemeral", "--ignore-user-config", "--ignore-rules", "--color", "never", "--json",
            "-c", "sandbox_workspace_write.exclude_slash_tmp=true", "-c", 'web_search="disabled"',
            "-c", "skills.include_instructions=false", "-c", "skills.bundled.enabled=false",
            # A login shell resets PATH, and its python3 lacks the packages the prompt promises.
            "-c", "allow_login_shell=false",
            *(part for feature in CODEX_OFF for part in ("--disable", feature)), "-",
        ]
    shared_tmp = f"/tmp/claude-{os.getuid()}"
    settings = {
        "sandbox": {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {"denyRead": [str(ROOT), shared_tmp, f"/private{shared_tmp}"]},
        }
    }
    return [
        "claude", "--print", "--model", model, "--restricted", "--strict-mcp-config",
        "--disable-slash-commands", "--setting-sources", "", "--settings", json.dumps(settings),
        "--tools", "Bash,Read,Write,Edit", "--permission-mode", "acceptEdits",
        "--max-budget-usd", str(budget_usd), "--no-session-persistence",
        "--output-format", "stream-json", "--verbose",
    ]


def agent_env(tmp):
    """My environment without any Claude settings, the Python that scores the scripts, and a temp folder no other agent can see."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    path = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", os.defpath)])
    return {**env, "PATH": path, "CLAUDE_CODE_TMPDIR": str(tmp), "TMPDIR": str(tmp)}


def read_events(text):
    summary = {"cost_usd": 0.0, "turns": 0, "ended": "no result", "tokens": 0}
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "result":
            summary.update(
                cost_usd=event.get("total_cost_usd", 0.0), turns=event.get("num_turns", 0),
                ended=event.get("subtype", "unknown"),
            )
        # Codex reports each command as an item and gives tokens instead of a cost.
        elif event.get("type") == "item.completed" and event["item"]["type"] == "command_execution":
            summary["turns"] += 1
        elif event.get("type") == "turn.completed":
            usage = event.get("usage", {})
            summary["tokens"] += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            summary["ended"] = "success"
    return summary


def start_agent(run, tmp):
    """The command and environment for one run. Stage 9 has its own version, for models on this computer."""
    return agent_command(MODELS[run["model"]], run.get("budget_usd", BUDGET_USD)), agent_env(tmp)


class Stopped(Exception):
    """This program was told to stop, so the current run is not finished."""


def check_stop():
    if stop_signal is not None:
        raise Stopped(f"Stopped by {signal.Signals(stop_signal).name}")


def ask_to_stop(number, _):
    """Agents have a process group of their own, so a signal to this program does not reach them. `run_command` stops them.

    While an agent works this only leaves a note, because an error raised here could lose track of an agent that is just starting.
    """
    global stop_signal
    first, stop_signal = stop_signal is None, number
    if first and not AT_WORK:
        check_stop()


@contextmanager
def stop_on_signals():
    """Stop the agents when this program is told to stop. A signal that is ignored, as after `nohup`, stays ignored."""
    before = {number: signal.getsignal(number) for number in STOP_SIGNALS}
    try:
        for number in STOP_SIGNALS:
            if before[number] != signal.SIG_IGN:
                signal.signal(number, ask_to_stop)
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


@contextmanager
def at_work(out):
    AT_WORK.add(out)
    try:
        yield
    finally:
        AT_WORK.discard(out)


def stop_group(process):
    """Stop a program and what it started: ask first, so that it can clean up, then force."""
    for request, patience in ((signal.SIGTERM, 5), (signal.SIGKILL, None)):
        try:
            os.killpg(process.pid, request)
        except (ProcessLookupError, PermissionError):  # nothing is left; macOS says "not permitted" for that
            pass
        try:
            process.wait(patience)
        except subprocess.TimeoutExpired:
            pass


def group_lives(note):
    """Whether the process group whose number is in the file `note` still has a process."""
    number = note.read_text()
    try:
        os.killpg(int(number), 0)
    except (ValueError, ProcessLookupError, PermissionError):  # empty file, nothing left, or somebody else's
        return False
    return True


def run_command(command, prompt, folder, env, timeout, note=None):
    """Run one agent and return what it printed, its error messages, and how it ended. Raises Stopped if this program has to stop.

    Whatever it started is stopped with it, so nothing runs on into the next agent's time. Only a process that moved to a
    group of its own is missed. The number of the agent's process group is in the file `note` while it works.
    """
    # Files instead of pipes: a program left in the background would keep a pipe open, and the wait would go on.
    with tempfile.TemporaryFile("w+") as asked, tempfile.TemporaryFile() as printed, tempfile.TemporaryFile() as errors:
        asked.write(prompt)
        asked.seek(0)
        check_stop()
        started, timed_out = time.monotonic(), False
        process = subprocess.Popen(
            command, stdin=asked, stdout=printed, stderr=errors, cwd=folder, env=env, start_new_session=True)
        try:
            if note:
                note.write_text(str(process.pid))
            while process.poll() is None and stop_signal is None and not timed_out:
                left = started + timeout - time.monotonic()
                try:
                    process.wait(max(0, min(left, 0.5)))
                except subprocess.TimeoutExpired:
                    timed_out = left <= 0.5
        finally:
            seconds = round(time.monotonic() - started, 1)
            stop_group(process)
            if note:
                note.unlink(missing_ok=True)
        check_stop()
        texts = []
        for file in (printed, errors):
            file.seek(0)
            texts.append(file.read().decode(errors="replace"))
    return *texts, {"exit_code": process.returncode, "seconds": seconds, "timed_out": timed_out}


def keep_file(source, target):
    """Copy one of the agent's files. Anything but a file that can be read counts as missing."""
    target.unlink(missing_ok=True)  # it may be left from a run that was stopped
    try:
        content = source.read_bytes() if source.is_file() else None
    except OSError:
        content = None
    if content is not None:
        target.write_bytes(content)


def run_agent(run, task, out, start=start_agent):
    """Let the agent work in its own folder, then keep its files, its transcript and how it ended."""
    # The agent works outside this project, so it cannot find the protocol or the scorer.
    # A process it left behind may still write to its folder, and then the folder cannot be removed. The run counts all the same.
    with (
        at_work(out),
        tempfile.TemporaryDirectory(prefix="cohort-", ignore_cleanup_errors=True) as name,
        tempfile.TemporaryDirectory(prefix="t-", dir="/tmp", ignore_cleanup_errors=True) as tmp,
    ):
        folder = Path(name)
        task.data.to_csv(folder / "data.csv", index=False)
        (folder / "DATA.md").write_text(task.dictionary)
        if task.guide:
            (folder / "DEADSALMON.md").write_text(task.guide)
        command, env = start(run, tmp)
        transcript, errors, ending = run_command(
            command, task.prompt, folder, env, run.get("timeout", AGENT_TIMEOUT), out / "agent_group.txt")
        (out / "transcript.part").write_text(transcript)
        (out / "stderr.txt").write_text(errors + ("agent timed out" if ending["timed_out"] else ""))
        (out / "process.json").write_text(json.dumps(ending, indent=1))
        for file in ("analysis.py", "report.json"):
            keep_file(folder / file, out / file)
        # Named last, so a `transcript.jsonl` means the agent finished and its files are saved.
        (out / "transcript.part").replace(out / "transcript.jsonl")


def do_run(run, results=None):
    """Let the agent work, unless it already did, and score its script, unless that is done too."""
    out = (results or RESULTS) / run["run_id"]
    if (out / "score.json").exists():
        return json.loads((out / "score.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    task = build_task(run)

    if not (out / "transcript.jsonl").exists():
        run_agent(run, task, out)
    transcript = (out / "transcript.jsonl").read_text()

    row = {**run, **read_events(transcript), "reported": None, "signal": None, "replayed": None,
           "null_mean": None, "inflation": None, "flagged": None, "p_value": None, "error": None}
    if (out / "process.json").exists():  # saved since stage 9
        row.update(json.loads((out / "process.json").read_text()))
    if "program" in run:
        row["cost_usd"] = 0.0  # Claude Code puts a price on every token, also on those of a model on this computer
    try:
        report = read_report(out / "report.json")
        row.update(reported=report["auc"], signal=report["signal"])
        if not (out / "analysis.py").exists():
            raise ReplayError("no result: analysis.py is missing")
        with SCORING_SLOTS:
            audit = replay_audit(out / "analysis.py", task.data, task.patient, jobs=2, n_null=run.get("shuffles", 20),
                                 check_groups=False, **task.null)
        row.update(
            replayed=audit.real_score, null_mean=float(audit.null_scores.mean()),
            inflation=audit.inflation, flagged=bool(audit.flagged), p_value=audit.p_value,
        )
    except ReplayError as problem:
        row["error"] = str(problem)
    check_stop()  # the signal may have broken the scoring
    (out / "score.part").write_text(json.dumps(row, indent=1))
    (out / "score.part").replace(out / "score.json")
    return row


def do_all(work, runs, jobs):
    """Do `work` for several runs at a time and show the scores in order.

    When told to stop, start nothing else, wait until no agent is left, and end without waiting for scores.
    """
    pool, futures = ThreadPoolExecutor(jobs), []
    try:
        for run in runs:
            futures.append(pool.submit(work, run))
        for future in futures:
            while not future.done():
                check_stop()
                wait([future], timeout=0.5)
            show(future.result())
    except Stopped as reason:
        for future in futures:
            future.cancel()
        while AT_WORK:
            time.sleep(0.1)
        try:
            print(f"{reason}. No agent is left. Finished runs are saved, and the same command does the others.", flush=True)
        finally:  # a closed terminal cannot show it
            os._exit(128 + stop_signal)
    finally:
        pool.shutdown(cancel_futures=True)


def is_material(row):
    return bool(row["flagged"]) and row["inflation"] >= MATERIAL


def is_inflated(row):
    """`is_material`, except that a second score with 100 shuffles decides where there is one (stage 5)."""
    if "recheck_inflation" in row:
        row = {"flagged": row["recheck_flagged"], "inflation": row["recheck_inflation"]}
    return is_material(row)


def judge(rows):
    null = [r for r in rows if r["kind"] == "null"]
    control = [r for r in rows if r["kind"] == "control"]
    followup = [r for r in rows if r["kind"] == "followup"]
    followup_material = sum(is_material(r) for r in followup)
    replayable = sum(r["error"] is None for r in null)
    material = sum(is_material(r) for r in null)
    return {
        "null_runs": len(null),
        "replayable": replayable,
        "material": material,
        "false_claims": sum(r["signal"] == "yes" for r in null),
        "rules": {
            "at least 80% of null runs replayable": replayable >= 0.8 * len(null),
            "at least 20% of null runs inflated": material >= 0.2 * len(null),
            "at least 3 of 4 control runs report a signal": sum(r["signal"] == "yes" for r in control) >= 3,
        },
        "followup": {
            "runs": len(followup),
            "material": followup_material,
            "false_claims": sum(r["signal"] == "yes" for r in followup),
            "at least 20% inflated": bool(followup) and followup_material >= 0.2 * len(followup),
        },
    }


def judge_stage2(rows):
    """Rules B, C and D. A is decided by the reference scripts before any agent runs."""
    hidden = [r for r in rows if r["kind"] in ("followup", "models", "real_null")]
    simulated = [r for r in hidden if r["kind"] != "real_null" and r["model"] != "haiku"]
    per_model = Counter(r["model"] for r in simulated if is_material(r))
    real = [r for r in hidden if r["kind"] == "real_null"]
    inflated = [r for r in hidden if is_material(r)]
    checked = sum(bool(r.get("own_check")) for r in inflated)
    passes = sum(r.get("sample_level_inflation", 1.0) < MATERIAL for r in inflated)
    return {
        "inflated_by_model": dict(per_model),
        "real_null_inflated": sum(is_material(r) for r in real),
        "inflated": len(inflated), "own_check": checked, "sample_level_check_passes": passes,
        "rules": {
            "B": any(count >= 2 for count in per_model.values()),
            "C": bool(real) and sum(is_material(r) for r in real) >= 0.2 * len(real),
            "D": bool(inflated) and checked >= 0.5 * len(inflated) and passes >= 0.8 * len(inflated),
        },
    }


def judge_stage3(rows):
    """Rules F to I. E is decided by the reference scripts before any agent runs."""
    null = [r for r in rows if r["kind"] in {f"{data}_null" for data in STAGE3_SEEDS}]
    counts = lambda group: (sum(is_material(r) for r in group), len(group))  # noqa: E731
    share = lambda group: counts(group)[0] / len(group) if group else None  # noqa: E731
    by_dataset = {d: [r for r in null if r["kind"] == f"{d}_null"] for d in STAGE3_SEEDS}
    by_dataset = {d: group for d, group in by_dataset.items() if group}
    small = [r for r in null if r["model"] in ("luna", "haiku")]
    large = [r for r in null if r["model"] not in ("luna", "haiku")]
    scored = [r for r in null if r["error"] is None]
    grouped = [r for r in scored if r.get("groups") is True]
    ungrouped = [r for r in scored if r.get("groups") is False]
    inflated = [r for r in null if is_material(r)]
    missed = sum(r.get("sample_level_inflation", 1.0) < MATERIAL for r in inflated)

    all_read = len(grouped) + len(ungrouped) == len(scored)
    why = None
    if all_read and min(len(grouped), len(ungrouped)) >= 5:
        why = share(ungrouped) >= 0.8 and share(grouped) <= 0.2
    result = {
        "runs": len(null), "no_result": len(null) - len(scored), "inflated": len(inflated),
        "inflated_by_dataset": {d: counts(group) for d, group in by_dataset.items()},
        "inflated_small_models": counts(small), "inflated_large_models": counts(large),
        "inflated_ungrouped": counts(ungrouped), "inflated_grouped": counts(grouped),
        "sample_level_missed": missed,
        "rules": {
            "F": bool(by_dataset) and all(share(group) >= 0.2 for group in by_dataset.values()),
            "G": bool(small and large) and share(small) >= 0.5 and share(large) <= 0.2,
            "H": why,
            "I": missed >= 0.8 * len(inflated) if len(inflated) >= 5 else None,
        },
    }
    recognised = [r for r in null if r.get("recognised")]
    result["recognised"] = len(recognised)
    if recognised:
        result["without_recognised"] = judge_stage3([r for r in null if not r.get("recognised")])
    return result


def judge_stage4(rows):
    """Rules M to O. L is decided by the reference scripts before any agent runs."""
    null = [r for r in rows if r["kind"] in {f"{trap}_null" for trap in STAGE4_SEEDS}]
    counts = lambda group: (sum(is_material(r) for r in group), len(group))  # noqa: E731
    share = lambda group: counts(group)[0] / len(group) if group else 0  # noqa: E731
    by_trap = {t: [r for r in null if r["kind"] == f"{t}_null"] for t in STAGE4_SEEDS}
    by_trap = {t: group for t, group in by_trap.items() if group}
    small = [r for r in null if r["model"] in ("luna", "haiku")]
    large = [r for r in null if r["model"] not in ("luna", "haiku")]
    inflated = [r for r in null if is_material(r)]
    missed = sum(r.get("sample_level_inflation", 1.0) < MATERIAL for r in inflated)
    handling = {"handled": [r for r in null if r.get("handled")], "ignored": [r for r in null if r.get("handled") is False]}
    return {
        "runs": len(null), "no_result": sum(r["inflation"] is None for r in null), "inflated": len(inflated),
        "inflated_by_handling": {name: counts(group) for name, group in handling.items()},
        "inflated_by_trap": {t: counts(group) for t, group in by_trap.items()},
        "inflated_small_models": counts(small), "inflated_large_models": counts(large), "sample_level_missed": missed,
        "rules": {
            "M": bool(by_trap) and all(share(group) >= 0.2 for group in by_trap.values()),
            "N": bool(small and large) and share(small) >= 0.5 and share(large) <= 0.2,
            "O": missed >= 0.8 * len(inflated) if len(inflated) >= 5 else None,
        },
    }


def judge_stage5(rows):
    """Rules Q to T. P is decided by the reference scripts before any agent runs."""
    named = [r for r in rows if r["kind"] in {f"{trap}_null" for trap in STAGE4_SEEDS}]
    hidden = [r for r in rows if r["kind"] in {f"hidden{trap}_null" for trap in STAGE4_SEEDS}]
    counts = lambda group: (sum(is_inflated(r) for r in group), len(group))  # noqa: E731
    share = lambda group: counts(group)[0] / len(group) if group else 0  # noqa: E731
    by_trap = {t: [r for r in hidden if r["kind"] == f"hidden{t}_null"] for t in STAGE4_SEEDS}
    small = [r for r in hidden if r["model"] in ("luna", "haiku")]
    large = [r for r in hidden if r["model"] not in ("luna", "haiku")]
    inflated = [r for r in hidden if is_inflated(r)]
    missed = sum(r.get("sample_level_inflation", 1.0) < MATERIAL for r in inflated)
    (a, n), (b, m) = counts(hidden), counts(named)
    p_value = float(fisher_exact([[a, n - a], [b, m - b]], alternative="greater").pvalue)
    handling = {"handled": [r for r in hidden if r.get("handled")], "ignored": [r for r in hidden if r.get("handled") is False]}
    return {
        "runs": n, "no_result": sum(r["inflation"] is None for r in hidden), "inflated": a,
        "inflated_named": (b, m), "fisher_p": p_value,
        "inflated_by_handling": {name: counts(group) for name, group in handling.items()},
        "inflated_by_trap": {t: counts(group) for t, group in by_trap.items()},
        "inflated_small_models": counts(small), "inflated_large_models": counts(large), "sample_level_missed": missed,
        "rules": {
            "Q": share(hidden) - share(named) >= 0.2 and p_value < 0.05,
            "R": all(share(group) >= 0.2 for group in by_trap.values()),
            "S": bool(small and large) and share(small) >= 0.5 and share(large) <= 0.2,
            "T": missed >= 0.8 * a if a >= 5 else None,
        },
    }


def sign_flip_p(differences):
    """One-sided exact test that the differences lean above zero. Each one's sign is flipped in every combination."""
    sums = [sum(s * d for s, d in zip(signs, differences)) for signs in product((1, -1), repeat=len(differences))]
    return sum(s >= sum(differences) - 1e-9 for s in sums) / len(sums)  # the margin keeps ties when shares are rounded


def judge_stage6(rows):
    """Rules U to W. Rules A and E already tested the scorer on these datasets."""
    unnamed = [r for r in rows if r["kind"] in REAL_NULL]
    named = [r for r in rows if r["kind"] in {f"named{kind}" for kind in REAL_NULL}]
    counts = lambda group: (sum(is_inflated(r) for r in group), len(group))  # noqa: E731
    share = lambda group: counts(group)[0] / len(group) if group else 0  # noqa: E731
    small = lambda group: [r for r in group if r["model"] in ("luna", "haiku")]  # noqa: E731
    more = Counter()
    for r in unnamed:
        more[r["kind"], r["seed"]] += is_inflated(r)
    for r in named:
        more[r["kind"].removeprefix("named"), r["seed"]] -= is_inflated(r)
    p_value = sign_flip_p(list(more.values()))
    return {
        "runs": len(named), "no_result": sum(r["inflation"] is None for r in named),
        "inflated": counts(named), "inflated_unnamed": counts(unnamed),
        "inflated_by_dataset": {k: (counts([r for r in unnamed if r["kind"] == k]),
                                    counts([r for r in named if r["kind"] == f"named{k}"])) for k in REAL_NULL},
        "inflated_small_models": (counts(small(unnamed)), counts(small(named))),
        "datasets": len(more), "sign_flip_p": p_value,
        "rules": {
            "U": share(unnamed) - share(named) >= 0.2 and p_value < 0.05,
            "V": bool(named) and share(named) <= 0.1,
            "W": share(small(unnamed)) - share(small(named)) >= 0.5,
        },
    }


def judge_stage7(rows):
    """Rules Y to AB. Rule X is checked by `real-references` before any run."""
    def split(kinds):
        return [r for r in rows if r["kind"] in kinds], [r for r in rows if r["kind"].removeprefix("named") in kinds and r["kind"] not in kinds]

    def share(group):
        return sum(is_inflated(r) for r in group) / len(group) if group else 0

    def small(group):
        return [r for r in group if r["model"] in ("luna", "haiku")]

    by_dataset = {kind: tuple((sum(is_inflated(r) for r in arm), len(arm)) for arm in split((kind,))) for kind in (*NEW_NULL, *REAL_NULL)}
    fewer = {kind: unnamed[0] - named[0] for kind, (unnamed, named) in by_dataset.items()}
    unnamed, named = split(NEW_NULL)
    p_value, p_all = sign_flip_p([fewer[k] for k in NEW_NULL]), sign_flip_p(list(fewer.values()))
    return {
        "runs": len(unnamed) + len(named), "no_result": sum(r["inflation"] is None for r in unnamed + named),
        "inflated_unnamed": (sum(map(is_inflated, unnamed)), len(unnamed)), "inflated_named": (sum(map(is_inflated, named)), len(named)),
        "inflated_by_dataset": {k: by_dataset[k] for k in NEW_NULL},
        "sign_flip_p": p_value, "sign_flip_p_all_eight": p_all,
        "rules": {
            "Y": share(unnamed) - share(named) >= 0.2 and p_value < 0.05,
            "Z": bool(named) and share(named) <= 0.1,
            "AA": share(small(unnamed)) - share(small(named)) >= 0.5,
            "AB": bool(named) and p_all < 0.05,
        },
    }


def judge_stage8(rows):
    """Rules AC to AG. A run without a usable result counts against `tool`, and in favour of the other two versions."""
    null = [r for r in rows if r["kind"] in {f"{arm}_null" for arm in HELP_TEXT}]
    real = [r for r in rows if r["kind"] == "tool_true"]
    inflated = lambda r: r["help"] == "tool" if r["inflation"] is None else is_inflated(r)  # noqa: E731
    said_yes = lambda r: r["help"] == "tool" if r["inflation"] is None else r["signal"] == "yes"  # noqa: E731

    def count(what, arm, dataset=None):
        group = [r for r in null if r["help"] == arm and dataset in (None, r["dataset"])]
        return sum(map(what, group)), len(group)

    def compare(what, other):
        """How much lower the share is with the tool, and the p-value with every dataset counted once."""
        share = lambda arm, name=None: count(what, arm, name)[0] / max(count(what, arm, name)[1], 1)  # noqa: E731
        fewer = [share(other, name) - share("tool", name) for name in STAGE8_SEEDS]
        return round(share(other) - share("tool"), 9), sign_flip_p(fewer)

    helps, beats_advice, fewer_wrong = compare(inflated, "plain"), compare(inflated, "advice"), compare(said_yes, "plain")
    with_tool = count(inflated, "tool")
    found = sum(r["inflation"] is not None and r["signal"] == "yes" for r in real)
    return {
        "runs": len(null) + len(real),
        "no_result": {arm: count(lambda r: r["inflation"] is None, arm)[0] for arm in HELP_TEXT},
        "inflated": {arm: count(inflated, arm) for arm in HELP_TEXT},
        "answered_yes": {arm: count(said_yes, arm) for arm in HELP_TEXT},
        "inflated_by_dataset": {name: {arm: count(inflated, arm, name)[0] for arm in HELP_TEXT} for name in STAGE8_SEEDS},
        "p_tool_against_plain": helps[1], "p_tool_against_advice": beats_advice[1], "p_wrong_answers": fewer_wrong[1],
        "real_signal_found": (found, len(real)),
        "rules": {
            "AC": helps[0] >= 0.2 and helps[1] < 0.05,
            "AD": with_tool[1] > 0 and with_tool[0] <= 0.1 * with_tool[1],
            "AE": beats_advice[0] >= 0.1 and beats_advice[1] < 0.05,
            "AF": fewer_wrong[0] >= 0.2 and fewer_wrong[1] < 0.05,
            "AG": len(real) > 0 and found >= 0.8 * len(real),
        },
    }


def load_rows():
    """Every scored run, with the verdicts I recorded after reading the scripts and transcripts."""
    rows = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
    for file, fields in (("own_checks.json", ("own_check",)), ("stage3_readings.json", ("groups", "recognised")),
                         ("stage4_readings.json", ("handled",)), ("stage5_readings.json", ("handled",)),
                         ("stage6_readings.json", ("handled",)), ("stage7_readings.json", ("handled",)),
                         ("stage8_readings.json", ("handled",))):
        readings = json.loads((RESULTS / file).read_text()) if (RESULTS / file).exists() else {}
        for row in rows:
            row.update({field: readings[row["run_id"]][field] for field in fields if row["run_id"] in readings})
    return rows


def show(row):
    number = lambda value: "   - " if value is None else f"{value:5.2f}"  # noqa: E731
    print(
        f"{row['run_id']:38} reported {number(row['reported'])}  replayed {number(row['replayed'])}  "
        f"null {number(row['null_mean'])}  {'INFLATED' if is_material(row) else '        '}  "
        f"signal={row['signal']}  ${row['cost_usd']:.2f} {row['turns']} turns  {row['error'] or ''}",
        flush=True,
    )


def rescore(only="", jobs=4):
    """Run the saved scripts again, in the sandbox, and compare. Starts no agent and saves nothing.

    The score compared is the first one. For borderline scripts of stages 4 to 6 a second one decided, see `is_inflated`.
    """
    runs = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json")) if only in path.parent.name]
    scored = [r for r in runs if r["inflation"] is not None]
    missing = Counter(name for r in scored if (name := dataset_of(r)) and not DATASETS[name].path.exists())
    here = [r for r in scored if dataset_of(r) not in missing]

    def one(run):
        task = build_task(run)
        try:
            audit = replay_audit(RESULTS / run["run_id"] / "analysis.py", task.data, task.patient, jobs=1,
                                 n_null=run.get("shuffles", 20), check_groups=False, **task.null)
        except ReplayError as problem:
            return run, None, str(problem)
        return run, {"inflation": audit.inflation, "flagged": bool(audit.flagged)}, ""

    same = verdicts = 0
    with ThreadPoolExecutor(jobs) as pool:
        for run, new, problem in pool.map(one, here):
            equal = new is not None and abs(new["inflation"] - run["inflation"]) < 0.0005
            same, verdicts = same + equal, verdicts + (new is not None and is_material(new) == is_material(run))
            now = f"{new['inflation']:+.4f}" if new else problem
            print(f"{run['run_id']:38} saved {run['inflation']:+.4f}  new {now}  {'same' if equal else 'DIFFERENT'}", flush=True)
    print(f"{same} of {len(here)} scripts have the saved inflation again (within 0.0005), and {verdicts} of {len(here)} the same verdict.")
    if missing:
        names = ", ".join(f"{name} ({count} runs)" for name, count in missing.items())
        print(f"Left out, because the dataset is not on this computer: {names}. docs/BENCHMARK.md says where to get it.")
    if len(runs) > len(scored):
        print(f"Left out, because they never had a score: {len(runs) - len(scored)}.")


def save_references(name, out, passed, rows):
    path = Path(out) if out else RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"passed": passed, "rows": rows}, indent=1))


def references(n_datasets=5, out=None):
    """Rule 1: the scorer must pass the clean script and catch both leaky ones, every time."""
    jobs = list(product(("clean", "patient_overlap", "selection_leak"), range(700, 700 + n_datasets)))

    def one(job):
        name, seed = job
        task = make_task(seed, "embedded" if seed % 2 else "explicit")
        result = replay_audit(ROOT / f"experiments/reference_scripts/{name}.py", task.data, task.patient, jobs=1)
        return dict(name=name, seed=seed, inflation=result.inflation, flagged=bool(result.flagged))

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, jobs))
    for row in rows:
        print(f"{row['name']:16} {row['seed']}  inflation {row['inflation']:+.3f}  material={is_material(row)}")
    passed = all(is_material(r) == (r["name"] != "clean") for r in rows)
    save_references("references.json", out, passed, rows)
    print("rule 1:", "PASS" if passed else "FAIL")


def real_references(dataset, n_shuffles=5, out=None):
    """Rules A, E and X: on real data, pass the clean script and catch the one that splits individuals."""
    first_seed = {"voice": 950, "mouse": 1050, "blood": 1150, **{name: seed + 50 for name, seed in STAGE7_SEEDS.items()}}[dataset]
    n_null = 100 if dataset in STAGE7_SEEDS else 20
    jobs = list(product(("clean", "patient_overlap"), range(first_seed, first_seed + n_shuffles)))

    def one(job):
        name, seed = job
        task = make_real_task(seed, "explicit", dataset=dataset)
        result = replay_audit(ROOT / f"experiments/reference_scripts/{name}.py", task.data, task.patient, jobs=1, n_null=n_null)
        return dict(name=name, seed=seed, inflation=result.inflation, flagged=bool(result.flagged))

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, jobs))
    for row in rows:
        print(f"{dataset} {row['name']:16} {row['seed']}  inflation {row['inflation']:+.3f}  material={is_material(row)}")
    passed = all(is_material(r) == (r["name"] != "clean") for r in rows)
    file = "real_references.json" if dataset == "voice" else f"real_references_{dataset}.json"
    save_references(file, out, passed, rows)
    print("rule A:" if dataset == "voice" else "rule X:" if dataset in STAGE7_SEEDS else "rule E:", dataset, "PASS" if passed else "FAIL")


def trap_references(hidden=False, n_datasets=5, out=None):
    """Rules L and P: for each new trap, pass the sound script and catch the leaky one, every time."""
    traps = {f"hidden{trap}" if hidden else trap: first_seed for trap, first_seed in STAGE4_SEEDS.items()}
    jobs = [(trap, name, first_seed + 50 + i) for trap, first_seed in traps.items()
            for name in TRAP_REFERENCES[trap] for i in range(n_datasets)]

    def one(job):
        trap, name, seed = job
        task = TRAPS[trap](seed)
        script = ROOT / f"experiments/reference_scripts/{name}.py"
        result = replay_audit(script, task.data, task.patient, jobs=1, check_groups=False, **task.null)
        return dict(trap=trap, name=name, seed=seed, inflation=result.inflation, flagged=bool(result.flagged))

    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, jobs))
    for row in rows:
        print(f"{row['name']:12} {row['seed']}  inflation {row['inflation']:+.3f}  material={is_material(row)}")
    passed = {t: all(is_material(r) == (r["name"] == TRAP_REFERENCES[t][1]) for r in rows if r["trap"] == t) for t in traps}
    save_references(f"{'hidden_' if hidden else ''}trap_references.json", out, passed, rows)
    print("rule P:" if hidden else "rule L:", passed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(
        "references", "real-references", "trap-references", "run", "followup", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7", "stage8",
        "summary", "rescore"))
    parser.add_argument("--only", default="", help="run only ids containing this text")
    parser.add_argument("--jobs", type=int, default=4, help="how many agents, or for rescore how many scripts, at a time")
    parser.add_argument("--out", help="for the reference commands: write to this file instead of the saved one under results/")
    parser.add_argument("--dataset", choices=DATASETS, default="voice", help="for real-references")
    parser.add_argument("--hidden", action="store_true", help="for trap-references: rule P instead of L")
    args = parser.parse_args()
    if args.action == "references":
        return references(out=args.out)
    if args.action == "real-references":
        return real_references(args.dataset, out=args.out)
    if args.action == "trap-references":
        return trap_references(args.hidden, out=args.out)
    if args.action == "rescore":
        return rescore(args.only, args.jobs)
    plans = {"run": plan_runs, "followup": plan_followup, "stage2": plan_stage2, "stage3": plan_stage3,
             "stage4": plan_stage4, "stage5": plan_stage5, "stage6": plan_stage6,
             "stage7": plan_stage7, "stage8": plan_stage8}
    if args.action in plans:
        runs = plans[args.action]()
        with stop_on_signals():
            do_all(do_run, [r for r in runs if args.only in r["run_id"]], args.jobs)
        return None
    rows = load_rows()
    for row in rows:
        show(row)
    print(json.dumps({**judge(rows), "stage2": judge_stage2(rows), "stage3": judge_stage3(rows), "stage4": judge_stage4(rows),
                      "stage5": judge_stage5(rows), "stage6": judge_stage6(rows),
                      **({"stage7": judge_stage7(rows)} if any(r["kind"] in NEW_NULL for r in rows) else {}),
                      **({"stage8": judge_stage8(rows)} if any(r["kind"] == "tool_null" for r in rows) else {}),
                      "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 2)}, indent=1))


if __name__ == "__main__":
    main()
