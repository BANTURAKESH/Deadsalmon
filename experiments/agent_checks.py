"""Two extra measures for inflated runs: does the usual label shuffle miss the problem, and did the
agent run one itself?

Usage: python experiments/agent_checks.py sample-level | recheck | own-check | stage3-readings
`recheck` scores borderline plate, time and real-data scripts again with 100 shuffles (stages 5 and 6).
`own-check` and `stage3-readings` print candidate lines. The verdicts in results/agents/own_checks.json and
stage3_readings.json come from reading them.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

from agent_pilot import REAL_NULL, RESULTS, build_task, is_inflated, is_material  # noqa: E402

from deadsalmon.agents import replay_audit  # noqa: E402

NO_SIGNAL_TRAPS = ("plate_null", "time_null", "hiddenplate_null", "hiddentime_null")
NAMED_REAL = tuple(f"named{kind}" for kind in REAL_NULL)
RECHECKED = (*NO_SIGNAL_TRAPS, *REAL_NULL, *NAMED_REAL)
NO_SIGNAL_HIDDEN = ("followup", "models", "real_null", "mouse_null", "blood_null")
LABEL = r"(?:y|labels?|outcome|target)\w*"
LABEL_SHUFFLE = re.compile(
    rf"permutation_test_score|(?:permutation|shuffle)\(\s*{LABEL}\b|\b{LABEL}\[[^\]]*permutation\("
)

GROUPING = re.compile(
    r"Group(?:K|Shuffle|Out)|GroupsOut|fcluster|linkage|AgglomerativeClustering|DBSCAN|KMeans|connected_components"
    r"|NearestNeighbors|kneighbors|corrcoef|cdist|pdist|duplicat|groups?\s*="
)
DATASET_NAMES = re.compile(
    r"down.?s? syndrome|ts65dn|trisom|higuera|gardiner|mice protein|\bUCI\b|multiple sclerosis|GSE\d+|\bGEO\b|parkinson",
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


def inflated_runs():
    rows = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("*/score.json"))]
    return [r for r in rows if r["kind"] in (*NO_SIGNAL_HIDDEN, *NO_SIGNAL_TRAPS, *NAMED_REAL) and (is_material(r) or is_inflated(r))]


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
