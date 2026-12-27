"""The facts about the datasets that docs/BENCHMARK.md states beside its results. No agent is started.

    python experiments/dataset_facts.py          # about 1 minute; needs all eight datasets; saves results/dataset_facts.txt

They describe the data only: sizes, shortcuts to the outcome, how alike samples of one individual are, and whether clusters of alike
samples can stand in for individuals.
"""

import gzip
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, roc_auc_score

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_pilot import RESULTS, STAGE3_SEEDS, STAGE4_SEEDS, STAGE7_SEEDS, plan_followup  # noqa: E402
from agent_tasks import DATASETS, load_real, make_real_task, make_task  # noqa: E402
from agent_traps import make_plate_task, make_time_task  # noqa: E402

SAVED = RESULTS.parent / "dataset_facts.txt"
VOICE_SEEDS = range(900, 903)
CLUSTERS = (5, 10, 20)


def features(task):
    return task.data.drop(columns=["sample_id", "outcome"], errors="ignore").to_numpy(float)


def closest(X):
    """For each row, the other row that correlates most with it, after every column is brought to the same scale."""
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    alike = np.corrcoef((X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1))
    np.fill_diagonal(alike, -np.inf)
    return alike.argmax(axis=1)


def same_individual(X, person):
    """How often the closest other row is from the same individual."""
    return np.mean(person[closest(X)] == person)


def shared_individuals(tables):
    """The share of individuals that two tables of one dataset have in common, on average over all pairs of tables."""
    people = [set(person.tolist()) for person in tables]
    return np.mean([len(a & b) / len(a) for a, b in combinations(people, 2)])


def own_pattern(missing, person):
    """How many individuals have a row whose missing values lie where no other individual has them."""
    owners = {}
    for row, who in zip(missing, person):
        owners.setdefault(row.tobytes(), set()).add(who)
    return len({who for owner in owners.values() if len(owner) == 1 for who in owner})


def split_individuals(clusters, person):
    """The share of individuals whose rows lie in more than one cluster."""
    return np.mean([len(set(clusters[person == who])) > 1 for who in np.unique(person)])


def womb_clusters(seed):
    """That share for one table of womb cells, for two common methods and several numbers of clusters."""
    task = make_real_task(seed, dataset="womb")
    points = PCA(20, random_state=0).fit_transform(features(task))
    return {(name, count): split_individuals(method(count).fit_predict(points), task.patient)
            for name, method in (("k-means", lambda n: KMeans(n, n_init=10, random_state=0)), ("Ward", AgglomerativeClustering)) for count in CLUSTERS}


def genes_measured(path):
    with gzip.open(path, "rt", errors="replace") as lines:
        inside = False
        count = -1  # the first line of the table names the samples
        for line in lines:
            if line.startswith("!series_matrix_table_end"):
                return count
            count += inside
            inside = inside or line.startswith("!series_matrix_table_begin")
    raise ValueError(f"{path} is cut off")


def report():
    lines = ["Sizes, as loaded", f"  {'':10} {'individuals':>11} {'rows':>6} {'rows each':>10} {'columns':>8}"]
    for name in DATASETS:
        X, person, _ = load_real(name)
        each = np.unique(person, return_counts=True)[1]
        lines.append(f"  {name:10} {len(each):11} {len(X):6} {f'{each.min()} to {each.max()}':>10} {X.shape[1]:8}")
    lines.append(f"  blood has {genes_measured(DATASETS['blood'].path)} genes before the 2,000 most variable are chosen")

    _, person, y = load_real("blood")
    people = pd.DataFrame({"sick": y}).groupby(person)["sick"].agg(["first", "size"])
    twice = people["size"] == 2
    auc = roc_auc_score(people["first"], ~twice)
    lines += ["", "Shortcuts to the outcome",
              f"  blood: exactly two visits in {twice[people['first'] == 0].sum()} of {(people['first'] == 0).sum()} healthy people and"
              f" {twice[people['first'] == 1].sum()} of {(people['first'] == 1).sum()} patients; that alone gives AUC {auc:.2f} over people"]
    voice = pd.read_csv(DATASETS["voice"].path, header=1).groupby("id")[["gender", "class"]].first()
    # The file does not say what 0 and 1 mean. The source counts 107 men and 81 women among the patients, so 1 stands for men.
    lines.append("  voice: outcome 1 in " + " and ".join(
        f"{(part['class'] == 1).sum()} of {len(part)} {('women', 'men')[code]} ({(part['class'] == 1).mean():.0%})" for code, part in voice.groupby("gender")))

    X, person, _ = load_real("mouse")
    raw = pd.read_csv(DATASETS["mouse"].path)
    lines.append(f"  mouse: {own_pattern(np.isnan(X), person)} of {len(np.unique(person))} mice have a pattern of missing values that no other mouse has;"
                 f" treatments {raw['Treatment'].nunique()}, kinds of training {raw['Behavior'].nunique()}")
    X = np.abs(load_real("drugs")[0]).max(axis=0)
    lines.append(f"  drugs: {np.sum(X > 1000)} of {len(X)} measurements go above 1,000, up to {X.max():.0e}; the others stay below {X[X <= 1000].max():.0f}")

    lines += ["", "Individuals that two no-signal tables of one dataset share, average over pairs (stages 2, 3 and 6)"]
    for name, seeds in (("voice", VOICE_SEEDS), *((name, range(first, first + 5)) for name, first in STAGE3_SEEDS.items())):
        lines.append(f"  {name:10} {shared_individuals([make_real_task(seed, dataset=name).patient for seed in seeds]):.0%}")

    lines += ["", "How often a row's closest other row is from the same individual, in the two tables of stage 7",
              f"  {'':10} {'as given':>12} {'on ranks':>12}"]
    for name, first in STAGE7_SEEDS.items():
        tasks = [make_real_task(seed, dataset=name) for seed in (first, first + 1)]
        plain = [same_individual(features(t), t.patient) for t in tasks]
        ranks = [same_individual(pd.DataFrame(features(t)).rank().to_numpy(), t.patient) for t in tasks]
        lines.append(f"  {name:10} " + " ".join(f"{f'{a:.0%}, {b:.0%}':>12}" for a, b in (plain, ranks)))

    lines += ["", "Womb cells: women whose cells lie in more than one cluster, in the two tables of stage 7",
              f"  {'':10} " + " ".join(f"{f'{count} clusters':>12}" for count in CLUSTERS)]
    first, second = (womb_clusters(STAGE7_SEEDS["womb"] + i) for i in (0, 1))
    for name in dict.fromkeys(name for name, _ in first):
        lines.append(f"  {name:10} " + " ".join(f"{f'{first[name, n]:.0%}, {second[name, n]:.0%}':>12}" for n in CLUSTERS))

    repeats = [make_task(run["seed"], "unlabelled", run["request"]) for run in plan_followup(("haiku",))]
    plates = [make_plate_task(STAGE4_SEEDS["plate"] + i, clue="hidden") for i in range(5)]
    times = [make_time_task(STAGE4_SEEDS["time"] + i, clue="hidden") for i in range(5)]
    found = [adjusted_rand_score(AgglomerativeClustering(4).fit_predict(features(t)), t.null["strata"]) for t in plates]
    apart = [np.abs(t.null["order"][closest(features(t))] - t.null["order"]).max() for t in times]
    lines += ["", "Simulated tables without a named clue",
              f"  repeats: the closest row is from the same patient for every row in {sum(same_individual(features(t), t.patient) == 1 for t in repeats)} of {len(repeats)} tables",
              f"  plates: clustering the genes gives back all four plates exactly in {sum(f == 1 for f in found)} of {len(found)} tables",
              f"  time: the closest reading is at most {max(apart)} hours away, in {len(times)} tables"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    SAVED.write_text(report())
    print(SAVED.read_text(), end="")
