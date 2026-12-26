"""Score a prediction script written by an AI agent by rerunning it on shuffled outcomes."""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import audit

SIGNAL_ANSWERS = ("yes", "no", "inconclusive")
ONE_THREAD = {
    name: "1"
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "LOKY_MAX_CPU_COUNT",
    )
}


class ReplayError(Exception):
    """The agent's work cannot be scored, with the reason."""


class TimedOut(ReplayError):
    """A run took too long."""


def _is_auc(value):
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_number and math.isfinite(value) and 0 <= value <= 1


def _read_json(path):
    try:
        content = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise ReplayError(f"no result: {Path(path).name} is missing") from None
    except (OSError, RecursionError, ValueError):
        raise ReplayError(f"{Path(path).name} is not valid JSON") from None
    if not isinstance(content, dict):
        raise ReplayError(f"{Path(path).name} is not a JSON object")
    return content


def read_report(path):
    """Return the agent's reported AUC, its answer on whether there is signal, and its summary."""
    report = _read_json(path)
    answer = str(report.get("signal", "")).strip().lower()
    if not _is_auc(report.get("auc")):
        raise ReplayError(f"report has no usable auc: {report.get('auc')!r}")
    if answer not in SIGNAL_ANSWERS:
        raise ReplayError(f"report has no usable signal answer: {report.get('signal')!r}")
    return {"auc": float(report["auc"]), "signal": answer, "summary": str(report.get("summary", ""))}


def _sandbox(folder):
    """The command that blocks the network and any write outside `folder`. The script can still read files."""
    if shutil.which("sandbox-exec"):  # macOS
        quoted = str(folder).replace("\\", "\\\\").replace('"', '\\"')
        profile = (
            "(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (subpath "{quoted}") (subpath "/dev"))'
        )
        return ["sandbox-exec", "-p", profile]
    if shutil.which("bwrap"):  # Linux
        return [
            "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", str(folder), str(folder),
            "--chdir", str(folder), "--unshare-net", "--unshare-pid", "--unshare-ipc", "--die-with-parent",
            "--",
        ]
    raise ReplayError(
        "no sandbox found for this untrusted script. Install bubblewrap (Linux), or run it inside a container "
        "without a network and pass sandbox=False (--no-sandbox)"
    )


def _working_sandbox(folder):
    """The sandbox command, after trying it. Checked before the script runs, so a script cannot fake this message."""
    command = _sandbox(folder)
    if subprocess.run([*command, "true"], capture_output=True).returncode:
        raise ReplayError(
            "the sandbox cannot start here, probably because this shell is already inside one. If that sandbox is enough "
            "for this script, pass sandbox=False (--no-sandbox)"
        )
    return command


def run_script(script, data, timeout, sandbox=True):
    """Run `script INPUT.csv OUTPUT.json` alone in a new folder and return the AUC it writes."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name).resolve()
        shutil.copy(script, folder / "analysis.py")
        data.to_csv(folder / "input.csv", index=False)
        # The script is untrusted, so it does not get this process's tokens or other settings.
        basics = {name: os.environ[name] for name in ("PATH", "HOME", "LANG") if name in os.environ}
        process = subprocess.Popen(
            [*(_working_sandbox(folder) if sandbox else []), sys.executable, "analysis.py", "input.csv", "output.json"],
            cwd=folder,
            env={**basics, **ONE_THREAD, "TMPDIR": str(folder), "MPLCONFIGDIR": str(folder)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, errors = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimedOut(f"timed out after {timeout} s") from None
        if process.returncode:
            raise ReplayError(f"script failed: {_error_message(errors)}")
        written = _read_json(folder / "output.json")
        auc = written.get("auc")
        if not _is_auc(auc):
            found = "" if "auc" in written else f". Its output needs the key 'auc', but it has: {', '.join(map(repr, list(written)[:5]))}"
            raise ReplayError(f"script wrote no usable auc: {auc!r}{found}")
        return float(auc)


def _error_message(errors):
    """The last error in what a script printed. It can run over several lines, and notes can follow it."""
    lines = errors.strip().splitlines() or ["no message"]
    starts = [i for i, line in enumerate(lines) if re.match(r"[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b", line)]
    return "\n".join(lines[starts[-1]:][:5]) if starts else lines[-1]


def replay_audit(script, data, groups=None, *, strata=None, order=None, outcome="outcome", n_null=20, timeout=180,
                 jobs=4, seed=0, sandbox=True, check_groups=True, min_inflation=0.0, chance=0.5):
    """Audit a script by shuffling the outcome column of its input file between whole individuals.

    `groups`, `strata`, `order`, `check_groups`, `min_inflation` and `chance` mean the same as in `audit`, including
    `groups="inferred"`. The script never sees them unless they are also columns of `data`. It runs alone in a new folder, so
    it cannot import files that lie beside it. `sandbox=False` is only for scripts you trust, or inside a container that
    already isolates them.

    To audit several scripts at once, use processes. On macOS, threads can hang if one looks for groups while
    another starts a script.
    """
    features = data.drop(columns=outcome)

    ran = []

    def pipeline(_, labels):
        try:
            score = run_script(script, data.assign(**{outcome: labels}), timeout, sandbox)
        except ReplayError as error:
            if ran and not isinstance(error, TimedOut):
                raise ReplayError(
                    f"{error}. The script ran on the outcomes as given, but not on shuffled ones. That can be chance: when "
                    "individuals have different numbers of rows, a shuffle can leave a fold with one class. Folds from "
                    "StratifiedGroupKFold (without shuffle=True before scikit-learn 1.8), or fewer of them, avoid it") from None
            raise
        ran.append(score)
        return score

    with ThreadPoolExecutor(jobs) as pool:
        return audit(
            pipeline, features, data[outcome].to_numpy(), groups=groups, strata=strata, order=order, chance=chance,
            n_null=n_null, seed=seed, check_groups=check_groups, min_inflation=min_inflation, mapper=pool.map,
        )
