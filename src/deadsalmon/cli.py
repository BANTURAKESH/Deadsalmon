"""Command line: rerun a prediction script on shuffled outcomes."""

import argparse
import json
import sys
import warnings

from .agents import ReplayError, replay_audit


def main(argv=None):
    options = _parser().parse_args(argv)
    try:
        import pandas as pd
    except ImportError:
        return _fail('deadsalmon replay needs pandas: pip install "deadsalmon[replay]"')
    try:
        # Read as text, so the script gets every value exactly as it stands in the file.
        data = pd.read_csv(options.data, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as error:
        return _fail(f"cannot read {options.data}: {error}")
    wanted = [options.outcome, options.groups, options.strata, options.order, *options.hide]
    missing = [name for name in wanted if name and name not in data.columns]
    if missing:
        return _fail(f"{options.data} has no column {', '.join(map(repr, missing))}")
    if options.order and options.infer_groups:
        return _fail("--order needs to know the real series, so it cannot be combined with --infer-groups")

    groups = "inferred" if options.infer_groups else data[options.groups].to_numpy() if options.groups else None
    try:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            result = replay_audit(
                options.script, data.drop(columns=options.hide), groups,
                strata=data[options.strata].to_numpy() if options.strata else None,
                order=_positions(data[options.order]) if options.order else None,
                outcome=options.outcome, n_null=options.n_null, timeout=options.timeout, jobs=options.jobs,
                seed=options.seed, sandbox=not options.no_sandbox,
            )
    except (ReplayError, ValueError) as error:
        return _fail(str(error))
    for note in dict.fromkeys(str(note.message) for note in notes if note.category is UserWarning):
        note = note.replace("Pass `groups`", "Pass --groups").replace('groups="inferred"', "--infer-groups")
        print(f"note: {note}", file=sys.stderr)

    inflated = bool(result.flagged and result.inflation >= options.min_inflation)
    if options.json:
        print(json.dumps({
            "inflated": inflated, "flagged": bool(result.flagged), "inflation": result.inflation,
            "real_score": result.real_score, "null_scores": result.null_scores.tolist(), "chance": result.chance,
            "p_value": result.p_value, "groups": "inferred" if options.infer_groups else options.groups,
            "strata": options.strata, "order": options.order,
        }, indent=1))
    else:
        print(_in_words(result, inflated, options))
    return int(inflated and options.fail_if_inflated)


def _positions(column):
    """The values to sort by: numbers if they all are, so "2" comes before "10", otherwise text such as ISO dates."""
    from pandas import to_numeric

    if (column.str.strip() == "").any():
        raise ValueError(f"`{column.name}` has empty cells, so its rows cannot be put in order")
    try:
        return to_numeric(column, errors="raise").to_numpy()
    except ValueError:
        if to_numeric(column, errors="coerce").notna().any():
            raise ValueError(f"`{column.name}` mixes numbers and text, so its rows cannot be put in order") from None
        return column.to_numpy()


def _in_words(result, inflated, options):
    if options.order:
        moved = f"rotated along `{options.order}`" + (f" within each `{options.groups}`" if options.groups else "")
    else:
        units = "guessed groups of rows" if options.infer_groups else f"`{options.groups}`" if options.groups else "single rows"
        moved = f"shuffled between {units}"
    verdict = "INFLATED" if inflated else "No inflation found"
    lines = [
        f"{verdict}. AUC {result.real_score:.3f} on the outcomes as given, {result.null_scores.mean():.3f} on average "
        f"when they are {moved} (chance is {result.chance:g}).",
    ]
    if not inflated and not options.groups and not options.order:
        lines.append("This does not clear the script: repeat samples that were not grouped can hide a leak.")
    return "\n".join(lines)


def _fail(reason):
    print(f"deadsalmon: {reason}", file=sys.stderr)
    return 2


def _parser():
    parser = argparse.ArgumentParser(prog="deadsalmon", description="Find out whether a pipeline scores above chance when there is no signal.")
    replay = parser.add_subparsers(dest="command", required=True).add_parser(
        "replay", help="rerun a script on shuffled outcomes",
        description='Runs `python SCRIPT INPUT.csv OUTPUT.json`, which must write {"auc": NUMBER}, on the data as given and '
                    "then with shuffled outcomes. Exit code 0: audited. 1: inflated, with --fail-if-inflated. 2: could not be audited.")
    replay.add_argument("script")
    replay.add_argument("data", help="CSV file the script was written for")
    replay.add_argument("--outcome", default="outcome", help="column to shuffle (default: outcome)")
    which = replay.add_mutually_exclusive_group()
    which.add_argument("--groups", metavar="COLUMN", help="column saying which rows belong to one individual")
    which.add_argument("--infer-groups", action="store_true", help="guess the individuals; can expose a leak, not rule one out")
    how = replay.add_mutually_exclusive_group()
    how.add_argument("--strata", metavar="COLUMN", help="only shuffle within this column, such as a batch or site")
    how.add_argument("--order", metavar="COLUMN", help="time or position: rotate outcomes along it instead, within each of --groups if given")
    replay.add_argument("--hide", metavar="COLUMN", action="append", default=[], help="leave this column out of what the script sees")
    replay.add_argument("--n-null", type=int, default=20, help="number of shuffles (default: 20)")
    replay.add_argument("--min-inflation", type=float, default=0.05, help="smallest AUC excess to call inflated (default: 0.05)")
    replay.add_argument("--timeout", type=float, default=180, help="seconds allowed per run (default: 180)")
    replay.add_argument("--jobs", type=int, default=4, help="runs at the same time (default: 4)")
    replay.add_argument("--seed", type=int, default=0)
    replay.add_argument("--json", action="store_true", help="print the result as JSON")
    replay.add_argument("--fail-if-inflated", action="store_true", help="exit with code 1 when the script is inflated")
    replay.add_argument("--no-sandbox", action="store_true", help="run without isolation; only for scripts you trust")
    return parser
