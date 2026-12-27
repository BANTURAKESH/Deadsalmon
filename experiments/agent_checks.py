"""Two extra measures for inflated runs: does the usual label shuffle miss the problem, and did the
agent run one itself?

Usage: python experiments/agent_checks.py sample-level | recheck | own-check | stage3-readings | description | seeds | tool-use | readers
`recheck` scores borderline plate, time and real-data scripts again with 100 shuffles (stages 5 and 6).
`own-check` and `stage3-readings` print candidate lines. The verdicts in results/agents/own_checks.json and
stage3_readings.json come from reading them. `description` counts the runs that ever printed DATA.md. `seeds` compares
sound scripts with and without a fixed seed. `tool-use` shows how the stage 8 agents used `deadsalmon`,
and `readers` how far the two readers of the stage 8 scripts agree.
"""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_pilot import NEW_NULL, REAL_NULL, RESULTS, build_task, is_inflated, is_material  # noqa: E402

from deadsalmon.agents import replay_audit  # noqa: E402

NO_SIGNAL_TRAPS = ("plate_null", "time_null", "hiddenplate_null", "hiddentime_null")
NAMED_REAL = tuple(f"named{kind}" for kind in REAL_NULL)
RECHECKED = (*NO_SIGNAL_TRAPS, *REAL_NULL, *NAMED_REAL)
NO_SIGNAL_HIDDEN = ("followup", "models", "real_null", "mouse_null", "blood_null")
STAGE7 = (*NEW_NULL, *(f"named{kind}" for kind in NEW_NULL))
CHECKED = (*NO_SIGNAL_HIDDEN, *NO_SIGNAL_TRAPS, *NAMED_REAL, *STAGE7)
NO_SIGNAL = ("null", *CHECKED)
LABEL = r"(?:y|labels?|outcome|target)\w*"
LABEL_SHUFFLE = re.compile(
    rf"permutation_test_score|(?:permutation|shuffle)\(\s*{LABEL}\b"
    # Labels held once per cluster go by any name, so accept whatever is not plainly a row number or X.
    r"|permutation\((?!\s*(?:len\(|n\b|n_|\d|X))|zip\([^)]*permutation\(|\b(?!X)\w+\[[^\]]*permutation\(",
)

GROUPING = re.compile(
    r"Group(?:K|Shuffle|Out)|GroupsOut|fcluster|linkage|AgglomerativeClustering|DBSCAN|KMeans|connected_components"
    r"|NearestNeighbors|kneighbors|corrcoef|cdist|pdist|duplicat|groups?\s*="
)
VERDICT = re.compile(r"(?P<inflated>INFLATED\. AUC|\"inflated\": true)|(?P<clean>No inflation found\. AUC|\"inflated\": false)|(?P<failed>deadsalmon: \S)")
DATASET_NAMES = re.compile(
    r"down.?s? syndrome|ts65dn|trisom|higuera|gardiner|mice protein|\bUCI\b|multiple sclerosis|GSE\d+|\bGEO\b|parkinson"
    r"|\bPTB\b|\bLINCS\b|cell painting|exposomics|stanley",
    re.IGNORECASE,
)


def written_code(transcript):
    """Every command and file the agent wrote, from Claude Code or Codex events."""
    code = []
    for line in transcript.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "assistant":
            for part in event["message"]["content"]:
                if part["type"] == "tool_use":
                    inputs = part["input"]
                    code += [inputs[key] for key in ("command", "content", "new_string") if key in inputs]
        elif event.get("type") == "item.completed" and event["item"]["type"] == "command_execution":
            code.append(event["item"]["command"])
    return code


def label_shuffles(transcript, script=""):
    """Lines that shuffle labels. Codex patches show no code, so the final script is searched as well."""
    lines = [line.strip() for block in [*written_code(transcript), script] for line in block.splitlines()]
    return list(dict.fromkeys(line for line in lines if LABEL_SHUFFLE.search(line)))


def grouping_lines(script):
    """Lines that may keep one individual's samples together."""
    return [line.strip() for line in script.splitlines() if GROUPING.search(line)]


def recognition(transcript):
    """What the agent itself wrote around any mention of a public dataset. Codex hides the model's reasoning."""
    said = []
    for line in transcript.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "assistant":
            said += [p.get("thinking") or p.get("text") or json.dumps(p.get("input", "")) for p in event["message"]["content"]]
        elif event.get("type") == "item.completed":
            said.append(event["item"].get("text") or event["item"].get("command") or "")
    return [t[max(0, m.start() - 80):m.end() + 120] for t in said if (m := DATASET_NAMES.search(t))]


def shown_to_agent(transcript):
    """The output of every command and file the agent looked at, in order."""
    shown = []
    for line in transcript.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "user" and isinstance(event["message"]["content"], list):
            for part in event["message"]["content"]:
                content = part.get("content") or ""
                shown.append(content if isinstance(content, str) else "\n".join(block.get("text", "") for block in content))
        else:
            shown.append(event.get("item", {}).get("aggregated_output") or "")
    return shown


def saw_description(transcript):
    """Whether the text of DATA.md, which starts with "# Data", was ever printed to the agent."""
    return any("# Data" in text for text in shown_to_agent(transcript))


def tool_checks(transcript):
    """What `deadsalmon replay` told the agent each time: "inflated", "clean" or "failed"."""
    return [found.lastgroup for text in shown_to_agent(transcript) for found in VERDICT.finditer(text)]


def guess_came_first(transcript):
    """Whether the agent ran or wrote code with `find_groups` in an earlier step than the one that showed the first verdict of `replay`."""
    for line in transcript.splitlines():
        if tool_checks(line):
            return False
        if any("find_groups" in code for code in written_code(line)):
            return True
    return False


def kappa(first, second):
    """Cohen's kappa: how much two readers agree beyond chance. 1 is full agreement, 0 is chance."""
    agree = np.mean([a == b for a, b in zip(first, second, strict=True)])
    by_chance = sum(first.count(label) * second.count(label) for label in set(first)) / len(first) ** 2
    return 1.0 if by_chance == 1 else float((agree - by_chance) / (1 - by_chance))


def compare_readers(readings, rows):
    """How often two readers agree on a script, and how many no-signal scripts were inflated for each way of splitting."""
    pairs = [(r["first_reader"], r["second_reader"]) for r in readings.values()]
    fields = ("method", "coverage", "other_leak")
    counts = {}
    for row in rows:
        if row["run_id"] in readings and row["kind"].endswith("_null"):
            key = row["help"], readings[row["run_id"]]["first_reader"]["method"]
            inflated, total = counts.get(key, (0, 0))
            counts[key] = inflated + bool(is_inflated(row)), total + 1
    return {
        "agree": {field: (sum(a[field] == b[field] for a, b in pairs), len(pairs)) for field in fields},
        "kappa": {field: round(kappa([a[field] for a, _ in pairs], [b[field] for _, b in pairs]), 2) for field in fields},
        "inflated": counts,
    }


def fixes_its_seed(script):
    return bool(re.search(r"random_state\s*=\s*(?!None)|(?:default_rng|RandomState)\(\s*\w|np\.random\.seed", script))


def inflated_runs():
    rows = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
    return [r for r in rows if r["kind"] in CHECKED and (is_material(r) or is_inflated(r))]


def needs_recheck(row):
    """20 shuffles leave these too close to the 0.05 limit to call."""
    return row["kind"] in RECHECKED and row["inflation"] is not None and 0.03 <= row["inflation"] <= 0.08


def recheck(run_id):
    """Score one script again with 100 shuffles that the first score did not use."""
    path = RESULTS / run_id / "score.json"
    row = json.loads(path.read_text())
    if "recheck_inflation" not in row:
        task = build_task(row)
        audit = replay_audit(path.parent / "analysis.py", task.data, task.patient, jobs=2, n_null=100, seed=1,
                             check_groups=False, **task.null)
        row.update(recheck_inflation=audit.inflation, recheck_flagged=bool(audit.flagged))
        path.write_text(json.dumps(row, indent=1))
    return row


def add_sample_level(row):
    """Audit the same script with labels shuffled sample by sample, as agents usually do."""
    if "sample_level_inflation" not in row:
        task = build_task(row)
        audit = replay_audit(RESULTS / row["run_id"] / "analysis.py", task.data, None, jobs=2, check_groups=False)
        row["sample_level_inflation"] = audit.inflation
        (RESULTS / row["run_id"] / "score.json").write_text(json.dumps(row, indent=1))
    return row


def main():
    if sys.argv[1:] == ["sample-level"]:
        with ThreadPoolExecutor(4) as pool:
            for row in pool.map(add_sample_level, inflated_runs()):
                print(f"{row['run_id']:28} patient-level {row['inflation']:+.2f}  sample-level {row['sample_level_inflation']:+.2f}")
    elif sys.argv[1:] == ["recheck"]:
        rows = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
        with ThreadPoolExecutor(4) as pool:
            for row in pool.map(recheck, [r["run_id"] for r in rows if needs_recheck(r)]):
                print(f"{row['run_id']:28} 20 shuffles {row['inflation']:+.3f}  100 shuffles {row['recheck_inflation']:+.3f}  inflated={is_inflated(row)}")
    elif sys.argv[1:] == ["own-check"]:
        for row in inflated_runs():
            folder = RESULTS / row["run_id"]
            found = label_shuffles((folder / "transcript.jsonl").read_text(), (folder / "analysis.py").read_text())
            print(row["run_id"], len(found), *found[:4], sep="\n    ")
    elif sys.argv[1:] == ["description"]:
        runs, seen = Counter(), Counter()
        for path in RESULTS.glob("*/transcript.jsonl"):
            model = json.loads((path.parent / "score.json").read_text())["model"]
            runs[model] += 1
            seen[model] += saw_description(path.read_text())
        for model in sorted(runs):
            print(f"{model:8} printed DATA.md in {seen[model]} of {runs[model]} runs")
    elif sys.argv[1:] == ["seeds"]:
        rows = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
        sound = [r for r in rows if r["kind"] in NO_SIGNAL and r["inflation"] is not None and not is_inflated(r)]
        for fixed in (True, False):
            excess = np.array([
                r["inflation"] for r in sound if fixes_its_seed((RESULTS / r["run_id"] / "analysis.py").read_text()) == fixed
            ])
            print(f"{'fixed seed' if fixed else 'other':10} {len(excess):3} sound no-signal scripts, mean AUC on shuffled labels"
                  f" 0.5 {excess.mean():+.4f} (standard error {excess.std(ddof=1) / len(excess) ** 0.5:.4f})")
    elif sys.argv[1:] == ["tool-use"]:
        for path in sorted(RESULTS.glob("tool-*/score.json")):
            row, script = json.loads(path.read_text()), path.parent / "analysis.py"
            uses_guess = script.exists() and "find_groups" in script.read_text()
            inflation = "none" if row["inflation"] is None else f"{row['inflation']:+.3f}"
            transcript = (path.parent / "transcript.jsonl").read_text()
            print(f"{row['run_id']:28} inflation {inflation:>6}  signal {row['signal']}  script uses the guess={uses_guess}"
                  f"  guess before the first check={guess_came_first(transcript)}  checks", *tool_checks(transcript))
    elif sys.argv[1:] == ["readers"]:
        rows = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
        summary = compare_readers(json.loads((RESULTS / "stage8_readings.json").read_text()), rows)
        for field, (same, total) in summary["agree"].items():
            print(f"{field:10} same answer for {same} of {total} scripts, kappa {summary['kappa'][field]:.2f}")
        for (version, method), (inflated, total) in sorted(summary["inflated"].items()):
            print(f"{version:6} {method:16} {inflated} of {total} inflated")
    elif sys.argv[1:] == ["stage3-readings"]:
        for folder in sorted(RESULTS.glob("*_*-*-*")):
            if folder.name.startswith(("mouse_", "blood_")) and (folder / "score.json").exists():
                row = json.loads((folder / "score.json").read_text())
                print(f"\n{folder.name}  inflation {row['inflation']}  signal {row['signal']}")
                print(*grouping_lines((folder / "analysis.py").read_text())[:12], sep="\n    ")
                print("  RECOGNISED?", recognition((folder / "transcript.jsonl").read_text())[:2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
