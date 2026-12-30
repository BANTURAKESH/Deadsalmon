"""Command line: rerun a prediction script on shuffled outcomes."""

from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import threading
import warnings
from difflib import get_close_matches
from hashlib import sha256
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

import numpy as np

from . import __version__
from .agents import ReplayError, replay_audit
from .core import POOLED, AuditResult, _sorts_by_time

if TYPE_CHECKING:  # pandas is loaded when the command runs, so that a missing one gives a clear message
    import pandas as pd

STOPPING = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)]  # Windows has no SIGHUP


def main(argv: list[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    in_main = threading.current_thread() is threading.main_thread()  # only that one may choose what a signal does
    before = {number: signal.getsignal(number) for number in STOPPING} if in_main else {}
    for number, handler in before.items():
        if handler != signal.SIG_IGN:  # nohup ignores a closed terminal
            signal.signal(number, _interrupt)
    try:
        return _replay(options)
    except KeyboardInterrupt:
        _fail("stopped")
        return 130
    finally:
        for number, handler in before.items():
            signal.signal(number, handler or signal.SIG_DFL)


def _interrupt(number: int, frame: FrameType | None) -> None:
    """Being ended, by `timeout`, a job queue or a closed terminal, stops the script as Ctrl-C does."""
    for each in STOPPING:  # one is enough: a second would break off the stopping
        signal.signal(each, signal.SIG_IGN)
    raise KeyboardInterrupt


def _replay(options: argparse.Namespace) -> int:
    try:
        import pandas as pd
    except ImportError:
        return _fail('deadsalmon replay needs pandas: pip install "deadsalmon[replay]"')
    try:
        # Read as text, so the script gets every value exactly as it stands in the file.
        data = pd.read_csv(options.data, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as error:
        return _fail(f"cannot read {options.data}: {error}")
    if not isinstance(data.index, pd.RangeIndex):
        return _fail(f"{options.data} has more values per row than column names. Give the first column a name")
    wanted = [options.outcome, options.groups, options.strata, options.order, *options.hide]
    missing = [name for name in wanted if name is not None and name not in data.columns]
    if missing:
        hint = " (name the column to predict with --outcome)" if options.outcome in missing else ""
        near = [name for wrong in missing for name in get_close_matches(wrong, data.columns, n=2)]
        meant = f". Did you mean {' or '.join(map(repr, near))}?" if near else "."
        return _fail(f"{options.data} has no column {', '.join(map(repr, missing))}{hint}{meant} It has: {', '.join(map(repr, data.columns[:10]))}")
    if options.outcome in options.hide:
        return _fail("--hide cannot hide the outcome, because the script needs it")
    if options.min_inflation is None:  # another score can have any unit, even without --lower-is-better
        options.min_inflation = 0.05 if options.score == "auc" else 0.0
    if not 0 <= options.min_inflation < float("inf"):
        return _fail("--min-inflation must be 0 or more")
    if not 1e-6 <= options.alpha <= 0.5:
        return _fail("--alpha must be between 0.000001 and 0.5, such as 0.05")
    if options.seed < 0:
        return _fail("--seed must be 0 or more")
    if not 0 < options.timeout <= 2e6:  # about three weeks, the longest that every system can wait
        return _fail("--timeout must be a number of seconds above 0, and at most 2000000")
    if options.infer_groups and options.no_repeats:
        return _fail("--infer-groups guesses the repeats that --no-repeats rules out. Use one of them")
    if options.jobs < 1:
        return _fail("--jobs must be 1 or more")
    if options.order and options.infer_groups:
        return _fail("--order needs to know the real series, so it cannot be combined with --infer-groups")
    if options.lower_is_better and options.score == "auc":
        return _fail("--lower-is-better is for errors, and an AUC is not one. Name the error with --score")
    if options.score != "auc" and options.chance is None and options.baseline is None:
        return _fail(f"--score {options.score} needs --chance NUMBER, or --baseline SCRIPT with a cross-validation you trust")

    try:
        _filled(data, options.outcome, "Drop those rows first")
        groups = "inferred" if options.infer_groups else _filled(data, options.groups)
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            result = replay_audit(
                options.script, data.drop(columns=options.hide), groups,
                strata=_filled(data, options.strata),
                order=_positions(data[options.order]) if options.order else None,
                outcome=options.outcome, n_null=options.n_null, alpha=options.alpha, timeout=options.timeout, jobs=options.jobs,
                seed=options.seed, sandbox=not options.no_sandbox, check_groups=not options.no_repeats,
                min_inflation=options.min_inflation, score=options.score, baseline=options.baseline,
                chance=0.5 if options.chance is None else options.chance, lower_is_better=options.lower_is_better, beside=options.beside,
                checkpoint=options.checkpoint,
            )
    except (ReplayError, OSError, ValueError) as error:
        return _fail(_as_options("\n".join([str(error), *(note.removeprefix("deadsalmon: ").capitalize() for note in getattr(error, "__notes__", []))])))
    for note in dict.fromkeys(str(note.message) for note in notes if note.category is UserWarning):
        if options.lower_is_better:  # that advice was followed
            note = note.replace("when lower scores are better (return errors as negative numbers) or ", "")
        print(f"note: {_as_options(note)}", file=sys.stderr)

    inflated = result.verdict == "inflated"
    if options.json:
        print(json.dumps({
            **result.to_dict(), "reasons": [_as_options(reason) for reason in _reasons(result, options)], "inflated": inflated,
            "score": options.score, "script_sha256": _sha256(options.script), "data_sha256": _sha256(options.data),
            "baseline": options.baseline, "baseline_sha256": _sha256(options.baseline) if options.baseline else None,
            "outcome": options.outcome, "groups": "inferred" if options.infer_groups else options.groups, "no_repeats": options.no_repeats,
            "strata": options.strata, "order": options.order, "hide": options.hide, "lower_is_better": options.lower_is_better, "timeout": options.timeout,
            "sandbox": not options.no_sandbox, "jobs": options.jobs,
            "with_sha256": {Path(file).name: _sha256(file) for file in options.beside},
        }, indent=1))
    else:
        print(_in_words(result, options))
    return int((inflated and options.fail_if_inflated) or (options.strict and result.verdict in ("inflated", "cannot tell")))


def _as_options(message: str) -> str:
    """The library's messages name Python arguments. Name the command line's options instead."""
    for argument, option in (("If the strata are the individuals, pass trusted_cv(..., groups=strata) as `chance`, and give copies one value in `strata`. If they really are different individuals, pass",
                              "If they really are different individuals, or the strata are the individuals, pass"),
                             ("pass groups=np.arange(len(y)) together with", "name a column with another value in every row as --groups, and hide it with --hide, together with"),
                             ("`groups`", "--groups"), ('groups="inferred"', "--infer-groups"), ("check_groups=False", "--no-repeats"),
                             ("`order`", "--order"), ("`strata`", "--strata"), ("min_inflation =", "--min-inflation"), ("`beside`", "--with"), ("Is `chance` right?", "Is --chance right?"),
                             ("Does the pipeline use the y it is given?", "Does the script read the input file it is given?"),
                             ("(n_null)", "(--n-null)"),
                             ("n_null must", "--n-null must"), ("return errors as negative numbers", "for errors, add --lower-is-better"),
                             ("pass a baseline function as `chance`", "pass a script with a cross-validation you trust as --baseline"),
                             ("pass trusted_cv(...) with your groups as `chance`", "pass a script that keeps the groups together as --baseline"),
                             ("also pass balanced=False if your folds", "split in the same way if your folds"),
                             ("or a cross-validation you trust as `chance`", "or a script with a cross-validation you trust as --baseline"),
                             ("pass a cross-validation you trust as `chance`", "pass a script with a cross-validation you trust as --baseline"),
                             (POOLED[5:], "pass a script that does the same with a cross-validation you trust as --baseline")):
        message = message.replace(argument, option)
    return message


def _filled(data: pd.DataFrame, name: str | None, advice: str = "Drop those rows, or give each unknown one its own value") -> np.ndarray | None:
    """The column called `name`, or None without a name. An empty cell would otherwise count as a value of its own."""
    if name is None:
        return None
    if empty := int(data[name].str.strip().isin(["", "NA", "NaN", "nan"]).sum()):
        raise ValueError(f"`{name}` has empty or NA cells in {empty} row{'s' if empty > 1 else ''}. {advice}")
    return np.asarray(data[name])


def _positions(column: pd.Series[Any]) -> np.ndarray:
    """The values to sort by: numbers if they all are, so "2" comes before "10", otherwise dates that sort as text."""
    from pandas import to_numeric

    if (column.str.strip() == "").any():
        raise ValueError(f"`{column.name}` has empty cells, so its rows cannot be put in order")
    try:
        return np.asarray(to_numeric(column, errors="raise"))
    except ValueError:
        if to_numeric(column, errors="coerce").notna().any():
            raise ValueError(f"`{column.name}` mixes numbers and text, so its rows cannot be put in order") from None
        if not _sorts_by_time(np.asarray(column)):
            raise ValueError(f"`{column.name}` must hold numbers, or dates written like 2024-01-31 and all in one time zone, or its order is unclear") from None
        return np.asarray(column)


def _looks_like_error(name: str) -> bool:
    """Whether a score with this name is usually better when it is lower."""
    return bool(re.match(r"(?!.*(neg|skill|explained)).*(error|loss|mse|msle|mae|mape|nll|deviance|brier|entropy|hinge|pinball|crps|perplexity|(?:^|_)wer$)", name, re.I))


def _in_words(result: AuditResult, options: argparse.Namespace) -> str:
    if options.order:
        moved = f"rotated along `{options.order}`" + (f" within each `{options.groups}`" if options.groups else "")
    else:
        units = "guessed groups of rows" if options.infer_groups else f"`{options.groups}`" if options.groups else "single rows"
        moved = f"shuffled between {units}" + (f" within each `{options.strata}`" if options.strata else "")
    verdict = "INFLATED" if result.verdict == "inflated" else result.verdict.capitalize()
    score = "AUC" if options.score == "auc" else f"Negative {options.score}" if options.lower_is_better else options.score
    lines = [
        f"{verdict}. {score} {result._shown(result.real_score)} on the outcomes as given, {result._shown(result.null_scores.mean())} on average "
        f"when they are {moved} (chance is {result.chance:g}).",
    ]
    if result.flagged and result.may_show_signal and options.strata:
        lines.append(f"This can be a leak, or `{options.strata}` itself predicting the outcome.")
    return "\n".join([*lines, *(_as_options(reason) for reason in _reasons(result, options))])


def _reasons(result: AuditResult, options: argparse.Namespace) -> list[str]:
    """Without the questions about chance if the score is an AUC, whose level is known. An error that is taken for a score turns every verdict round, so that comes first."""
    known = options.score == "auc" and options.chance is None
    error = _looks_like_error(options.score) and not options.lower_is_better and result.null_scores.max() > 0 and not result.null_scores.min() > 0 > result.chance
    first = [f"If {options.score} is an error, add --lower-is-better."] if error else []
    return first + [reason for reason in result.reasons() if not (known and reason.startswith(("Is `chance`", "This also trusts that the score")))]


def _sha256(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _fail(reason: str) -> int:
    print(f"deadsalmon: {reason}", file=sys.stderr)
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deadsalmon", description="Find out whether a pipeline scores above chance when there is no signal.")
    parser.add_argument("--version", action="version", version=f"deadsalmon {__version__}")
    replay = parser.add_subparsers(dest="command", required=True).add_parser(
        "replay", help="rerun a script on shuffled outcomes",
        description='Runs `python SCRIPT INPUT.csv OUTPUT.json`, which must write {"auc": NUMBER} (or another --score), on the data as given and '
                    "then with shuffled outcomes. The script runs in a new folder: name the files that it imports with --with. Exit code 0: audited. 1: inflated, with --fail-if-inflated or --strict, or cannot tell, with --strict. 2: could not be audited.")
    replay.add_argument("script")
    replay.add_argument("data", help="CSV file the script was written for")
    replay.add_argument("--outcome", default="outcome", help="column to shuffle (default: outcome)")
    which = replay.add_mutually_exclusive_group()
    which.add_argument("--groups", metavar="COLUMN", help="column saying which rows belong to one individual")
    which.add_argument("--infer-groups", action="store_true", help="guess the individuals; can expose a leak, not rule one out")
    replay.add_argument("--no-repeats", action="store_true", help="every row is a different individual (with --groups: every group is; with --order: all rows are one series), or --strata names the individuals")
    how = replay.add_mutually_exclusive_group()
    how.add_argument("--strata", metavar="COLUMN", help="only shuffle within this column, such as a batch or site, or the individual if its outcome changes")
    how.add_argument("--order", metavar="COLUMN", help="time (numbers, or dates like 2024-01-31) or position: rotate outcomes along it instead, as one series, or one for each of --groups")
    replay.add_argument("--hide", metavar="COLUMN", action="append", default=[], help="leave this column out of what the scripts see, the --baseline too")
    replay.add_argument("--score", metavar="KEY", default="auc", help="the score that the script writes, where higher is better (default: auc)")
    replay.add_argument("--lower-is-better", action="store_true", help="the --score is an error. The result then shows its negative, so that higher is better")
    replay.add_argument("--with", metavar="FILE", action="append", default=[], dest="beside", help="a file that the script or the --baseline imports or reads, put beside it")
    level = replay.add_mutually_exclusive_group()
    level.add_argument("--chance", type=float, help="that score without any signal (default: 0.5, for an AUC)")
    level.add_argument("--baseline", metavar="SCRIPT", help="a second script that writes the same score from a cross-validation you trust")
    replay.add_argument("--n-null", type=int, default=20, help="number of shuffles (default: 20)")
    replay.add_argument("--alpha", type=float, default=0.05, help="how often a sound script may be called inflated by chance (default: 0.05)")
    replay.add_argument("--min-inflation", type=float, help="smallest excess to call inflated, in the units of the score (default: 0.05 for the score auc, 0 for any other --score)")
    replay.add_argument("--timeout", type=float, default=180, help="seconds allowed per run (default: 180)")
    replay.add_argument("--jobs", type=int, default=4, help="runs at the same time (default: 4)")
    replay.add_argument("--seed", type=int, default=0)
    replay.add_argument("--checkpoint", metavar="FILE", help="keep the finished scores in this file, so that the same command goes on after a stop, or with a larger --n-null")
    replay.add_argument("--json", action="store_true", help="print the result as JSON")
    replay.add_argument("--fail-if-inflated", action="store_true", help="exit with code 1 when the script is inflated")
    replay.add_argument("--strict", action="store_true", help="exit with code 1 when the script is inflated, and also when the audit cannot tell")
    replay.add_argument("--no-sandbox", action="store_true", help="run without isolation; only for scripts you trust")
    return parser
