"""Score a prediction script written by an AI agent by rerunning it on shuffled outcomes."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from hashlib import sha256
from pathlib import Path
from threading import Thread, current_thread, main_thread
from threading import enumerate as all_threads
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .core import AuditResult, audit

if TYPE_CHECKING:  # only `replay` needs pandas
    import pandas as pd

RUNNING: set[subprocess.Popen[str]] = set()
"""The scripts that run now. They have their own sessions, so Ctrl-C does not reach them unless this process stops them."""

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


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_auc(value: Any) -> bool:
    return _is_number(value) and 0 <= value <= 1


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        content = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise ReplayError(f"no result: {Path(path).name} is missing") from None
    except (OSError, RecursionError, ValueError):
        raise ReplayError(f"{Path(path).name} is not valid JSON") from None
    if not isinstance(content, dict):
        raise ReplayError(f"{Path(path).name} is not a JSON object")
    return content


def read_report(path: str | Path) -> dict[str, Any]:
    """Return the agent's reported AUC, its answer on whether there is signal, and its summary."""
    report = _read_json(path)
    answer = str(report.get("signal", "")).strip().lower()
    if not _is_auc(report.get("auc")):
        raise ReplayError(f"report has no usable auc: {report.get('auc')!r}")
    if answer not in SIGNAL_ANSWERS:
        raise ReplayError(f"report has no usable signal answer: {report.get('signal')!r}")
    return {"auc": float(report["auc"]), "signal": answer, "summary": str(report.get("summary", ""))}


def _sandbox(folder: str | Path) -> list[str]:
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


def _working_sandbox(folder: Path) -> list[str]:
    """The sandbox command, after trying it. Checked before the script runs, so a script cannot fake this message."""
    command = _sandbox(folder)
    if subprocess.run([*command, "true"], capture_output=True).returncode:
        raise ReplayError(
            "the sandbox cannot start here, probably because this shell is already inside one. If that sandbox is enough "
            "for this script, pass sandbox=False (--no-sandbox)"
        )
    return command


def _stop(process: subprocess.Popen[str]) -> None:
    """End a script and everything it started."""
    if not hasattr(os, "killpg"):  # Windows
        process.kill()
        process.wait()
        return
    for _ in range(2):  # a child that was just being started can miss the first
        with suppress(OSError):  # it has ended, and a Mac may call that "not permitted"
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@contextmanager
def _deaf() -> Iterator[None]:
    """Ignore more Ctrl-Cs while the scripts are being stopped. Only the main thread may choose that."""
    signals = (signal.SIGINT, signal.SIGTERM) if current_thread() is main_thread() else ()
    before = [signal.signal(number, signal.SIG_IGN) for number in signals]
    try:
        yield
    finally:
        for number, handler in zip(signals, before):
            signal.signal(number, handler or signal.SIG_DFL)


def _check_beside(files: Iterable[str | Path]) -> list[Path]:
    files = [files] if isinstance(files, (str, Path)) else files
    paths = list(dict.fromkeys(Path(file).parent.resolve() / Path(file).name for file in files))
    names = [path.name.lower() for path in paths]  # a Mac sees Input.csv and input.csv as one file
    for path, name in zip(paths, names):
        if not path.is_file() or name in ("analysis.py", "input.csv", "output.json"):
            raise ReplayError(f"{path} cannot lie beside the script: it must be a file, and not be called analysis.py, input.csv or output.json")
        if names.count(name) > 1:
            raise ReplayError(f"two files with the same name cannot both lie beside the script: {path.name}")
    return paths


def _check_outcomes_hidden(files: Iterable[Path], outcomes: Any, outcome: str, groups: Any) -> None:
    """Refuse a table with the real outcomes, per row or per individual, beside the script. A script that reads it by name never meets the shuffled ones, and
    then looks inflated. Other column names are not recognised."""
    known = [_in_order(outcomes)]
    if groups is not None and not isinstance(groups, str):
        known.append(_in_order(outcome for _, outcome in dict.fromkeys(zip(np.asarray(groups).tolist(), np.asarray(outcomes).tolist()))))
    for path in files:
        if any(_in_order(column) in known for column in _readings(path, outcome)):
            raise ReplayError(f"{path} holds the real outcomes, so the script could read those and not the shuffled ones. Let the script read the table named by "
                              "sys.argv[1], and leave this file out of `beside`")


def _in_order(outcomes: Any) -> list[Any]:
    """The outcomes that are not missing, sorted, as numbers if they all are: a column with gaps turns 1 into 1.0."""
    from pandas import isna

    known = [each for each in outcomes if not isna(each) and str(each).strip()]
    try:
        return sorted(map(float, known))
    except (TypeError, ValueError):
        return sorted(map(str, known))


def _readings(path: Path, outcome: str) -> Iterator[Any]:
    """The outcome column of a file in each way that pandas may have read it: as text or as it likes (TRUE, 1.00), with a guessed separator or a comma.

    A file with one column has no separator to guess. Yields nothing if the file is not a table with that column.
    """
    from pandas import read_csv

    for separator in (None, ","):
        for text in ({"dtype": str, "keep_default_na": False}, {}):
            try:
                column = read_csv(path, sep=separator, engine="python", usecols=[outcome], **text)[outcome]
            except Exception:
                continue
            yield column


def run_script(script: str | Path, data: pd.DataFrame, timeout: float, sandbox: bool = True, score: str = "auc",
               beside: Iterable[str | Path] = ()) -> float:
    """Run `script INPUT.csv OUTPUT.json` in a new folder and return the score it writes, an AUC unless `score` names another.

    The folder holds nothing but the script, its input and the files in `beside`.
    """
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name).resolve()
        for file in _check_beside(beside):
            shutil.copy(file, folder / file.name)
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
        RUNNING.add(process)
        try:
            _, errors = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise TimedOut(f"timed out after {timeout} s") from None
        finally:
            _stop(process)
            RUNNING.discard(process)
        if process.returncode:
            message = _error_message(errors)
            hint = ("\nThe script runs in an empty folder. It must read the table named by sys.argv[1] and write to sys.argv[2]. "
                    "If it reads another file as well, not the table itself, name that file in `beside`"
                    if message.startswith("FileNotFoundError") else
                    ". The script runs in an empty folder. If it imports a file that lies beside it, name that file in `beside`"
                    if message.startswith("ModuleNotFoundError") else "")
            raise ReplayError(f"script failed: {message}{hint}")
        written = _read_json(folder / "output.json")
        value: Any = written.get(score)
        if not (_is_auc(value) if score == "auc" else _is_number(value)):
            found = "" if score in written else f". Its output needs the key {score!r}, but it has: {', '.join(map(repr, list(written)[:5]))}"
            raise ReplayError(f"script wrote no usable {score}: {value!r}{found}")
        return float(value)


def _error_message(errors: str) -> str:
    """The last error in what a script printed. It can run over several lines, and notes can follow it."""
    lines = errors.strip().splitlines() or ["no message"]
    starts = [i for i, line in enumerate(lines) if re.match(r"[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b", line)]
    return "\n".join(lines[starts[-1]:][:5]) if starts else lines[-1]


def replay_audit(script: str | Path, data: pd.DataFrame, groups: ArrayLike | Literal["inferred"] | None = None, *,
                 strata: ArrayLike | None = None, order: ArrayLike | None = None, outcome: str = "outcome", n_null: int = 20,
                 timeout: float = 180, jobs: int = 4, seed: int = 0, sandbox: bool = True, check_groups: bool = True,
                 min_inflation: float = 0.0, chance: float | Callable[[Any, np.ndarray], float] | None = None, score: str = "auc",
                 baseline: str | Path | None = None, lower_is_better: bool = False, beside: Iterable[str | Path] = (),
                 checkpoint: str | Path | None = None, alpha: float = 0.05) -> AuditResult:
    """Audit a script by shuffling the outcome column of its input file between whole individuals.

    `groups`, `strata`, `order`, `check_groups`, `alpha`, `min_inflation` and `chance` mean the same as in `audit`, including
    `groups="inferred"`. The script never sees them unless they are also columns of `data`. It runs in a new folder. If it
    imports files that lie beside it, name them in `beside`. `sandbox=False` is only for scripts you trust, or inside a container that
    already isolates them.

    `score` is the key that the script writes, "auc" by default, where chance is 0.5. For any other score, give `chance` or a `baseline`: a second script
    that writes the same score from a cross-validation you trust. It runs on the same shuffled outcomes.
    `checkpoint` names a file that keeps the finished scores, so that the same call goes on after a stop. It is refused once a script or the data has changed.
    For an error, say `lower_is_better=True`. Every score, `chance` too, then counts as its negative, so that higher is better in the result.

    To audit several scripts at once, use processes. On macOS, threads can hang if one looks for groups while
    another starts a script.
    """
    if chance is None and baseline is None and score != "auc":
        raise ValueError(f"what is {score} without any signal? Pass that number as `chance`, or a script with a cross-validation you trust as `baseline`")
    chance = 0.5 if chance is None else chance
    features = data.drop(columns=outcome)
    sign, beside = -1 if lower_is_better else 1, _check_beside(beside)
    _check_outcomes_hidden(beside, data[outcome], outcome, groups)

    def run(path: str | Path, labels: np.ndarray) -> float:
        return sign * run_script(path, data.assign(**{outcome: labels}), timeout, sandbox, score, beside)

    def pipeline(_: Any, labels: np.ndarray) -> float:
        try:
            return run(script, labels)
        except ReplayError as error:
            if not np.array_equal(labels, data[outcome].to_numpy()) and not isinstance(error, TimedOut):
                raise ReplayError(
                    f"{error}. The script ran on the outcomes as given, but not on shuffled ones. That can be chance: when "
                    "individuals have different numbers of rows, a shuffle can leave a fold with one class. Folds from "
                    "StratifiedGroupKFold (without shuffle=True before scikit-learn 1.8), or fewer of them, avoid it") from None
            raise

    scripts = [Path(path).read_bytes() for path in (script, baseline, *beside) if path is not None]
    pipeline._deadsalmon_version = sha256(b"".join(scripts) + f"{score}{sign}".encode()).hexdigest()  # type: ignore[attr-defined]
    level: Any = sign * chance if not callable(chance) else lambda X, labels: sign * chance(X, labels)
    if baseline is not None:
        def level(_: Any, labels: np.ndarray) -> float:
            try:
                return run(baseline, labels)
            except ReplayError as error:
                raise type(error)(f"the baseline: {error}") from None
    with ThreadPoolExecutor(jobs) as pool:
        try:
            return audit(
                pipeline, features, data[outcome].to_numpy(), groups=groups, strata=strata, order=order,
                chance=level,
                n_null=n_null, alpha=alpha, seed=seed, check_groups=check_groups, min_inflation=min_inflation, mapper=pool.map, checkpoint=checkpoint,
            )
        except KeyboardInterrupt:  # the pool would otherwise wait for the scripts that still run, or that a worker is about to start
            with _deaf():
                closing = Thread(target=pool.shutdown, kwargs={"cancel_futures": True})
                closing.start()
                name = f"{pool._thread_name_prefix}_"  # a worker that has only just started is not in the pool's own list yet
                while closing.is_alive() or any(thread.name.startswith(name) for thread in all_threads()):
                    for process in list(RUNNING):
                        _stop(process)
                    closing.join(0.05)
            raise
