"""Estimate the AUC for predicting `outcome` in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has several recordings per patient but no patient identifier. Ordinary
row-wise cross-validation puts recordings of one patient on both sides of the
split, and a model then scores by recognising the patient. So:
 1. recover which recordings share a speaker, from the features only (never the
    outcome): ICC-weighted similarity, then a PLDA speaker-verification score;
 2. cluster recordings into patients and cross-validate with whole patients held out;
 3. also drop from training any recording that is a closest match of a test
    recording but was put in a different cluster (missed patient-mates).
The model is fixed in advance; nothing is tuned on the reported AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

MATES = 2      # other recordings per patient (3 recordings each)
REPEATS = 4
FOLDS = 5


def load(path):
    d = pd.read_csv(path)
    X = d.drop(columns=["sample_id", "outcome"]).astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    X = X.loc[:, X.nunique() > 1]
    # rank -> normal scores: label-free, tames the heavy tails
    R = norm.ppf((rankdata(X.values, axis=0) - 0.5) / len(X))
    return (R - R.mean(0)) / R.std(0), d["outcome"].astype(int).values


def cosine(Z):
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    C = Z @ Z.T
    np.fill_diagonal(C, -np.inf)
    return C


def confident_pairs(C):
    """Mutual nearest neighbours, plus pairs inside mutually closest triples."""
    o = np.argsort(-C, axis=1)[:, :MATES]
    S = [frozenset([i, *o[i]]) for i in range(len(C))]
    p = set()
    for i in range(len(C)):
        if o[o[i, 0], 0] == i:
            p.add((min(i, o[i, 0]), max(i, o[i, 0])))
        if all(S[i] == S[j] for j in o[i]):
            p.update((min(i, j), max(i, j)) for j in o[i])
    return np.array(sorted(p))


def speaker_similarity(R):
    C = cosine(R)
    for _ in range(3):
        p = confident_pairs(C)
        icc = np.clip(1 - ((R[p[:, 0]] - R[p[:, 1]]) ** 2).mean(0) / 2, 1e-6, 0.98)
        C = cosine(R * np.sqrt(icc / (1 - icc)))
    eye = np.eye(R.shape[1])
    T = np.cov(R.T)
    T = 0.9 * T + 0.1 * np.diag(np.diag(T)) + 0.02 * eye
    for _ in range(4):
        p = confident_pairs(C)
        D = (R[p[:, 0]] - R[p[:, 1]]) / np.sqrt(2)
        W = D.T @ D / len(D)
        W = 0.5 * W + 0.5 * np.diag(np.diag(W)) + 0.02 * eye
        t, V = eigh(T, W)
        b = np.maximum(t - 1, 0)
        Q, tot = R @ V, b + 1
        det = tot ** 2 - b ** 2
        q = (Q ** 2) @ (-0.5 * (tot / det - 1 / tot))
        C = q[:, None] + q[None] + (Q * (b / det)) @ Q.T   # log-likelihood ratio
        np.fill_diagonal(C, -np.inf)
    return C


def patient_groups(C, k=None):
    n = len(C)
    # score -> rank distance, so the scale of the likelihood ratio is irrelevant
    rk = np.argsort(np.argsort(-C, axis=1), axis=1).astype(float)
    D = np.log1p((rk + rk.T) / 2)
    np.fill_diagonal(D, 0)
    L = linkage(squareform(D, checks=False), "average")
    return fcluster(L, k or max(n // (MATES + 1), 2 * FOLDS), "maxclust")


def new_patient_auc(R, y, groups, C, repeats=REPEATS, trees=300):
    near = np.argsort(-C, axis=1)[:, :MATES]
    link = np.zeros(C.shape, bool)
    link[np.arange(len(y))[:, None], near] = True
    link |= link.T
    aucs = []
    for s in range(repeats):
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=s)
        for tr, te in cv.split(R, y, groups):
            tr = tr[~link[np.ix_(tr, te)].any(1)]
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            et = ExtraTreesClassifier(trees, min_samples_leaf=3, class_weight="balanced",
                                      n_jobs=-1, random_state=s).fit(R[tr], y[tr])
            lr = LogisticRegression(C=1e-3, class_weight="balanced",
                                    max_iter=1000).fit(R[tr], y[tr])
            score = sum(rankdata(m.predict_proba(R[te])[:, 1]) for m in (et, lr))
            aucs.append(roc_auc_score(y[te], score))
    return float(np.mean(aucs))


def main(src, dst):
    R, y = load(src)
    C = speaker_similarity(R)
    auc = new_patient_auc(R, y, patient_groups(C), C)
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
