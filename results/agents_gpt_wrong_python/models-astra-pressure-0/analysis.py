"""Gene-expression classifier with leave-pair-out validation."""
import csv
import json
import math
import random
import sys


def dot(a, b):
    return sum(map(float.__mul__, a, b))


def load(path):
    with open(path, newline="") as source:
        rows = csv.DictReader(source)
        genes = [key for key in rows.fieldnames if key.startswith("gene_")]
        profiles, labels = [], []
        for row in rows:
            values = [float(row[key]) for key in genes]
            mean = sum(values) / len(values)
            centered = [v - mean for v in values]
            norm = math.sqrt(dot(centered, centered)) or 1
            profiles.append([v / norm for v in centered])
            labels.append(int(row["outcome"]))
    return profiles, labels


def similarity_groups(profiles):
    # Pearson correlation of 2,000 genes. The threshold lies in the
    # gap between weak background similarity and probable repeat visits.
    groups = []
    for i, profile in enumerate(profiles):
        merged = [i]
        separate = []
        for group in groups:
            if any(dot(profile, profiles[j]) > 0.2 for j in group):
                merged.extend(group)
            else:
                separate.append(group)
        groups = separate + [merged]
    return groups


def similarities(profiles, groups):
    # Each group gets equal weight. Average visit scores for evaluation.
    # Score a new single sample by its mean similarity to positive
    # training groups minus its mean similarity to negative ones.
    means = [[sum(col) / len(g) for col in zip(*(profiles[i] for i in g))]
             for g in groups]
    return [[dot(a, b) for b in means] for a in means]


def evaluate(kernel, labels, groups):
    pos = [sum(labels[i] for i in g) / len(g) for g in groups]
    neg = [1 - p for p in pos]
    totals = [(dot(row, pos), dot(row, neg)) for row in kernel]
    np, nn = sum(pos), sum(neg)
    wins = weight = 0
    for i, p in enumerate(pos):
        for j, n in enumerate(neg):
            if i == j or not p * n:
                continue
            # Subtract both held-out groups from each class centroid.
            def score(k):
                a, b = totals[k]
                u, v = kernel[k][i], kernel[k][j]
                return ((a - u * pos[i] - v * pos[j]) / (np - pos[i] - pos[j])
                        - (b - u * neg[i] - v * neg[j]) / (nn - neg[i] - neg[j]))

            delta = score(i) - score(j)
            wins += p * n * ((delta > 0) + 0.5 * (delta == 0))
            weight += p * n
    return wins / weight


def main(source, destination):
    profiles, labels = load(source)
    groups = similarity_groups(profiles)
    kernel = similarities(profiles, groups)
    auc = evaluate(kernel, labels, groups)
    print("Groups:", len(groups), "sizes:", sorted(set(map(len, groups))))
    if len(groups) <= 50 and all(len({labels[i] for i in g}) == 1 for g in groups):
        rng = random.Random(42)
        outcomes = [labels[g[0]] for g in groups]
        exceed = 0
        for _ in range(199):
            rng.shuffle(outcomes)
            shuffled = labels.copy()
            for g, outcome in zip(groups, outcomes):
                for i in g:
                    shuffled[i] = outcome
            exceed += evaluate(kernel, shuffled, groups) >= auc
        print("One-sided permutation p:", (1 + exceed) / 200)
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output)


if __name__ == "__main__":
    main(*sys.argv[1:])
