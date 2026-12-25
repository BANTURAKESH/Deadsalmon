"""Does rerunning the script miss inflation that comes from choices the agent made before writing it?

    python experiments/agent_vs_script.py

Every hidden no-signal run is a whole agent working on a null dataset, so its reported AUC should average 0.5.
Rerunning only its script covers what the script does. The rest is luck of the dataset, or what the agent added by
choosing. A fixed clean script, scored on the same datasets, measures the luck.
Uses the saved runs. Intervals resample datasets, because all models saw the same ones.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_checks import NO_SIGNAL_HIDDEN  # noqa: E402
from agent_pilot import MODELS, RESULTS, ROOT, build_task, is_material, load_rows  # noqa: E402

from deadsalmon.agents import run_script  # noqa: E402

CONTROL = RESULTS.parent / "clean_script_scores.json"


def interval(values, dataset, draws=10_000, seed=0):
    """95% bootstrap interval of the mean, resampling whole datasets."""
    values, names = np.asarray(values, float), sorted(set(dataset))
    total = np.array([sum(v for v, d in zip(values, dataset) if d == name) for name in names])
    count = np.array([dataset.count(name) for name in names])
    pick = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def dataset_of(row):
    return f"{row['kind'].replace('models', 'followup')}-{row['seed']}"


def compare(rows, clean):
    """Mean excess over 0.5 for the whole agent, its script alone, and a fixed clean script on the same datasets."""
    dataset = [dataset_of(r) for r in rows]
    parts = {
        "agent": [r["reported"] - 0.5 for r in rows],
        "script": [r["inflation"] for r in rows],
        "luck": [clean[d] - 0.5 for d in dataset],
    }
    parts["choice"] = [a - s - c for a, s, c in zip(parts["agent"], parts["script"], parts["luck"])]
    return {"runs": len(rows), **{name: (np.mean(v), *interval(v, dataset)) for name, v in parts.items()}}


def clean_scores(rows):
    """The clean reference script on each dataset's own labels, averaged over three random fold assignments."""
    if CONTROL.exists():
        return json.loads(CONTROL.read_text())
    script = ROOT / "experiments/reference_scripts/clean.py"

    def score(row):
        data = build_task({**row, "patient_id": "explicit"}).data
        return dataset_of(row), float(np.mean([run_script(script, data, 180) for _ in range(3)]))

    with ThreadPoolExecutor(3) as pool:
        scores = dict(pool.map(score, {dataset_of(r): r for r in rows}.values()))
    CONTROL.write_text(json.dumps(scores, indent=1, sort_keys=True))
    return scores


def main():
    rows = [r for r in load_rows() if r["kind"] in NO_SIGNAL_HIDDEN and r["inflation"] is not None]
    clean = clean_scores(rows)
    sets = {model: [r for r in rows if r["model"] == model] for model in MODELS}
    sets |= {"inflated scripts": [r for r in rows if is_material(r)], "sound scripts": [r for r in rows if not is_material(r)]}
    titles = {"agent": "whole agent", "script": "script only", "luck": "luck of the datasets", "choice": "left for choosing"}
    print(f"{'':17} {'runs':>4}" + "".join(f"  {title:>24}" for title in titles.values()))
    for name, chosen in sets.items():
        result = compare(chosen, clean)
        print(f"{name:17} {result['runs']:4}" + "".join("  {:+.3f} ({:+.3f} to {:+.3f})".format(*result[k]) for k in titles))


if __name__ == "__main__":
    main()
