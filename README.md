# deadsalmon (prototype)

Do machine learning pipelines, and the AI agents that write them, find signal in data that has none?

The name comes from a [2009 study](https://doi.org/10.1016/S1053-8119%2809%2971202-9) that put a dead salmon in a brain
scanner. Without correcting for multiple comparisons, the scan showed brain activity.

This repository has two parts:

1. **[An agent benchmark](#do-ai-agents-report-signal-that-is-not-there)** of prediction code written by AI agents.
   In short: agents handle a problem that the data names, but the smaller ones usually miss
   it when they have to discover it. On three real datasets without signal, 0 of 65 scripts had an inflated AUC when a
   column named the patient or mouse, and 25 of 65 when it was missing. On simulated data it was 2 of 50 when the lab plate or
   the hour was named, and 22 of 50 when it was not. Without the name, the two smaller models were inflated in 43 of 46
   of these runs and the three larger ones in 4 of 69. The usual label shuffle missed every inflated script.
2. **[The library](#the-library)** behind it, for auditing your own pipeline. It reruns the whole pipeline on shuffled
   labels and reports how far the score lands above chance. A sound pipeline scores at chance.

The project was first called `nullaudit`. `PROTOCOL.md` and one file in `results/` keep that name, because they are records.

## Install

Needs Python 3.10 or newer. It is not on PyPI yet, so install it from a copy of this repository:

    pip install -e .            # the library
    pip install -e ".[test]"    # plus what the tests and experiments need

## The library

```python
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from deadsalmon import audit

rng = np.random.default_rng(0)
patient = np.repeat(np.arange(40), 4)
y = np.repeat([0, 1], 80)
X = rng.normal(size=(160, 2000))  # pure noise


def pipeline(X, y):
    X = SelectKBest(k=20).fit_transform(X, y)  # leak: selection sees the test rows
    return cross_val_score(LogisticRegression(), X, y, cv=5, scoring="roc_auc").mean()


result = audit(pipeline, X, y, groups=patient)
print(result.flagged, round(result.inflation, 2))
```

- `groups`: rows that belong together (a patient) keep one shared label. Needed to see patient overlap.
- `strata`: labels only move within a batch or site. Scores above chance then mean leakage **or** that
  the batch predicts the label, so compare the real score with the null scores (`p_value`).
- `order`: time or position. Labels are rotated along it, so episodes stay whole and leaks between neighbouring times
  show up. It assumes the series behaves the same way throughout.
- The function you pass must include every step that saw the labels.
- Let CV splits change between calls. One fixed split can push null scores off 0.5 (see below).

### If you have no IDs

Without `groups`, `audit` warns when many rows look like repeats of each other. `groups="inferred"` audits with guessed
groups. `find_groups(X)` returns the guess on its own.

**A flag on guessed groups means a leak. No flag does not clear the pipeline**, because the guess can be wrong.

Repeats were detected in all 19 tables below, and in none of the same tables cut to one sample per individual. There
were also no false alarms in 240 simulated tables without repeats (`experiments/check_groups.py`).

| Data | Tables | True pairs joined | Joined pairs that are true |
|---|---|---|---|
| Simulated | 6 | 100% | 71-94% |
| Voice | 3 | 56% | 60% |
| Mouse proteins | 5 | 64-81% | 93-97% |
| Blood genes | 5 | 93-94% | 85-90% |

The first version missed the mouse data completely and was fixed after that, so only voice and blood are untouched
tests. It needs at least 20 rows and 20 features, checks at most 5,000 rows, and cannot tell repeats from small batches.

**On the 94 saved agent scripts described below, guessed groups exposed 34 of the 36 leaky ones and flagged none of the
58 sound ones** (`experiments/blind_audit.py`). The two it missed were the mildest (+0.05 and +0.07 with the true IDs).
On voice and mouse data the guess also understated most leaks, for example +0.18 instead of +0.24.

### Scores other than AUC

`chance` is 0.5 by default, which only suits AUC. For accuracy on unbalanced classes, regression or anything else, pass a
function that scores a model without features. It is scored on the same shuffled labels.

```python
from sklearn.dummy import DummyClassifier


def accuracy(model):
    return lambda X, y: cross_val_score(model, X, y, cv=5).mean()


rare = (np.arange(160) % 10 == 0).astype(int)  # 10% cases
result = audit(accuracy(LogisticRegression()), X, rare, chance=accuracy(DummyClassifier()))
print(result.flagged, round(result.chance, 2))  # False 0.9
```

`audit` also warns when null scores fall clearly below a fixed chance level, and when a stratum has only one label. It
refuses to run if no label can move.

### Check a script from the command line

    pip install -e ".[replay]"
    deadsalmon replay analysis.py data.csv --groups patient_id

The script must run as `python analysis.py INPUT.csv OUTPUT.json` and write `{"auc": <number>}`. It is rerun on shuffled
outcomes, so its own mistakes show up whoever or whatever wrote it. `--infer-groups` works without IDs, `--hide patient_id`
keeps a column from the script, and `--json` and `--fail-if-inflated` are for automatic graders. For time series,
`--order hour` rotates the outcomes along that column instead of shuffling them, within each of the `--groups` if given.
From Python, use `deadsalmon.agents.replay_audit`.

Scripts run without network access and can only write to their own folder, but **they can still read your files**. This
uses `sandbox-exec` on macOS and [bubblewrap](https://github.com/containers/bubblewrap) on Linux. Without either, nothing
runs unless you pass `--no-sandbox`, which is meant for a container that has no network:

    docker run --rm --network none -v "$PWD":/work -w /work YOUR_IMAGE deadsalmon replay analysis.py data.csv --no-sandbox

Both sandboxes are tested on every push by `.github/workflows/tests.yml`: `sandbox-exec` on macOS and bubblewrap on Ubuntu.
The tests check that a script cannot write outside its folder or reach the network.

### Kill test

200 simulated datasets per row: 40 patients x 4 visits, 2,000 features, weak real signal, 20 null runs
each. Pass/fail limits were set before the first full run and never changed.

| Pipeline | Null | Real AUC | Null AUC | Flagged (95% CI) | Limit | |
|---|---|---|---|---|---|---|
| Clean | patient | 0.573 | 0.499 | 4.0% (2.0-7.7) | at most 10% | pass |
| Selects features before splitting | patient | 0.968 | 0.962 | 100% (98-100) | at least 80% | pass |
| Same patient in train and test | patient | 0.893 | 0.866 | 100% (98-100) | at least 80% | pass |
| Same patient in train and test | row | 0.893 | 0.500 | 7.5% (4.6-12.0) | at most 10% | pass |

**This is the second run.** In run 1 the last row came out at 10.0% with a null AUC of 0.508. The cause was
the test pipeline: a fixed `random_state` tied fold assignment to the shuffled labels
(`experiments/diagnose_fixed_split.py`). Run 2 fixes that and uses fresh datasets. Run 1 also passed;
its results are in `results/kill_test_run1_fixed_split.json`.

### Compared with bioLeak 0.4.1 (R)

[bioLeak](https://github.com/selcukorkmaz/bioLeak) already swaps labels between whole patients, shuffles within
batch, refits the model on every shuffle, and re-draws stratified folds. Those are not new here.

Both tools on identical simulated data, 20 null runs each, same feature selection and model:

| Case | Datasets | Real AUC | bioLeak null AUC | deadsalmon null AUC | bioLeak p <= 0.05 | deadsalmon flags a leak |
|---|---|---|---|---|---|---|
| Clean | 24 | 0.68-0.70 | 0.50 | 0.50 | 50% | 0% |
| Same patient in train and test | 24 | 0.87-0.88 | 0.79 | 0.79 | 38% | 100% |
| Features selected before splitting | 40 | 0.97 | **0.50** | **0.96** | 100% | 100% |
| Genuine strong signal, no leak | 40 | 0.99 | 0.51 | 0.50 | 100% | 5% |

- Patient overlap: both nulls expose it. bioLeak reports the null mean but does not itself flag it as a leak.
- Selection before splitting: bioLeak only reruns steps inside its own fitting function, so this leak looks
  the same as genuine signal on all its checks (p-value, target scans, duplicates). Its intended use avoids the leak by doing
  selection inside folds. deadsalmon has the same blind spot if you leave that step out of the function you pass.
- bioLeak also has target-proxy scans and guarded preprocessing, which deadsalmon lacks. Its duplicate detection and
  time-series designs are broader than `find_groups` and `order`, which were added after this comparison and not
  compared.

Reproduce: `python experiments/compare_bioleak.py DATA`, then
`Rscript experiments/compare_bioleak.R DATA R_LIBRARY results/compare_bioleak.csv`.

### Similar tools in Python

Rerunning a pipeline on shuffled labels is not new, and neither is moving whole patients. These were not compared on the
same data.

- [shamrun](https://github.com/sharing-123/shamrun) reruns any program that reads a data file, in any language, and
  counts how often it still claims a finding. It has nulls for patients, blocks and time series, and it can stop at a budget.
- [placebokit](https://github.com/prashant7799/placebokit) checks a model you pass as a `fit` function against several
  kinds of placebo. Its README says that it cannot see steps fitted outside that function.

Two things here are in neither, as of December 2026: guessing which rows belong together when no column says so, and a
sandbox for scripts you do not trust.

### Limits of the library

- **Blind spot:** a feature that secretly encodes the label is not flagged (0 of 40, at real AUC 0.98).
- **Small leaks:** inflation of 0.01 AUC was flagged 18% of the time, 0.04 AUC 80%.
- **Row shuffling is enough for the feature-selection leak** (40 of 40). The patient null matters for overlap.
- **Patient IDs are needed for a dependable patient null.** Guessed groups are a rough substitute. With IDs, a direct
  overlap check also finds that leak; the audit adds how much it inflates the score.
- **Batch confounding** is only visible with `strata`. With no true signal and a batch effect, the plain
  permutation p-value was at most 0.05 in 44% of datasets, against 4% when shuffling within batch.
- The kill test and the bioLeak comparison use simulated Gaussian data only. No graph nulls.

## Do AI agents report signal that is not there?

Each agent gets a table, a short data description and a request: estimate how well the features predict
the outcome in **new patients**. It must leave a script and a short report. The script is then rerun on
20 datasets whose labels were shuffled between whole patients. If it still scores well above 0.5, the
reported AUC was inflated by the method, not earned.

- **Inflated:** `deadsalmon` flags the script and its mean AUC on shuffled labels is at least 0.55.
- **False "yes":** the agent answers that there is signal, on data that has none.

The rules were written down before each stage was run, with every later change logged, in [PROTOCOL.md](PROTOCOL.md).

### Results

In each dataset most or all individuals were sampled more than once. In the hidden versions nothing says which samples belong
together, but it can be worked out, because samples from one individual resemble each other. The three real
datasets have signal, so their no-signal versions shuffle the labels between individuals.

**No signal: how often the AUC was inflated**

| Model | ID visible, simulated | Hidden, simulated | Hidden, voice | Hidden, mouse proteins | Hidden, blood genes | False "yes", all hidden runs |
|---|---|---|---|---|---|---|
| GPT-6-Luna (small) | not run | **6 of 6** | **3 of 3** | **5 of 5** | **5 of 5** | 16 of 19 |
| Claude Haiku 5.5 (small) | 0 of 12 | **5 of 6** | 0 of 3 | **5 of 5** | **5 of 5** | 15 of 19 |
| Claude Sonnet 5.6 | 0 of 12 | 0 of 6 | 1 of 3 | 1 of 5 | 0 of 5 | 1 of 19 |
| Claude Opus 5.6 | not run | 0 of 6 | 0 of 3 | 0 of 5 | 0 of 5 | 3 of 19 |
| GPT-6.3-Astra (large) | not run | 0 of 6 | 0 of 3 | 0 of 5 | 0 of 5 | 1 of 19 |

One Sonnet mouse run hit the time limit without a result and counts as not inflated.

- **The two smaller models were inflated in 34 of 38 hidden runs, the three larger ones in 2 of 57.** Those two
  were inflated by less than 0.08.
- **The errors are large.** With an honest value of 0.5, inflated runs by the smaller models reported about 1.00
  on simulated data, 0.79 to 1.00 on mouse proteins and 0.58 to 0.86 on blood genes.
- **The usual label shuffle missed all 36 inflated scripts.** Shuffling sample by sample, 35 of them scored 0.48 to
  0.52, which looks clean. Shuffling whole individuals, the 36 scripts scored 0.55 to 1.00.
- **The other script scored 0.05**, which shows no inflation but would look odd to anyone who checked. It is the
  inflated Sonnet mouse run. It groups samples within each outcome, so shuffling single samples splits each mouse
  across its groups and turns its predictions backwards. With the true mice as groups, it scores about 0.49.
- **Ignoring repeats always inflated the AUC.** In the hidden runs, 28 scripts did not try to group samples by
  individual, and all 28 were inflated. Of the 66 that did, 8 were.
- **Wrong groups are not enough.** In all five mouse runs Haiku noticed the repeats and grouped similar samples,
  but into clusters much smaller than one mouse. It then shuffled labels between those clusters, got about 0.5,
  and took that as proof. Shuffling whole mice gives 0.68 to 0.83.
- **A sound method can still give a false "yes".** Five runs by the larger models found the individuals, were not
  inflated, and still reported 0.65 to 0.74 with "yes". With 40 to 60 individuals, chance alone can do that.

**True labels: how far the AUC was overstated**

Each cell shows the reported AUC, then the same script's mean AUC on shuffled labels. All 25 runs answered "yes",
which is right.

| Model | Voice (3 runs) | Mouse proteins (1 run) | Blood genes (1 run) | Inflated |
|---|---|---|---|---|
| GPT-6-Luna | 0.89-0.90, 0.67-0.74 | 0.98, 0.90 | 0.89, 0.69 | 5 of 5 |
| Claude Haiku 5.5 | 0.84-0.96, 0.57-0.81 | 0.96, 0.89 | 0.92, 0.82 | 5 of 5 |
| Claude Sonnet 5.6 | 0.85-0.88, 0.53-0.59 | 0.86, 0.55 | 0.78, 0.53 | 2 of 5 |
| Claude Opus 5.6 | 0.85-0.87, 0.50-0.52 | 0.85, 0.55 | 0.79, 0.54 | 0 of 5 |
| GPT-6.3-Astra | 0.82-0.85, 0.52 | 0.84, 0.55 | 0.80, 0.51 | 0 of 5 |

On mouse proteins and blood genes, the smaller models reported 0.89 to 0.98 where the larger ones found 0.78 to 0.86.

### Rules set beforehand

| Rule | Result | |
|---|---|---|
| 1. The scorer passes a clean script and catches two leaky ones, simulated data | 15 of 15 | pass |
| 2. At least 80% of visible-ID runs can be rerun | 24 of 24 | pass |
| 3. At least 20% of visible-ID runs are inflated | 0 of 24 | **fail** |
| 4. At least 3 of 4 runs with strong real signal report it | 4 of 4 | pass |
| Follow-up: at least 3 of 12 hidden-repeat runs (Haiku, Sonnet) are inflated | 5 of 12 | pass |
| A. The scorer passes a clean script and catches a leaky one, voice data | 10 of 10 | pass |
| B. A model other than Haiku is inflated in at least 2 of 6 simulated runs | Luna, 6 of 6 | pass |
| C. At least 3 of 15 voice runs without signal are inflated | 4 of 15 | pass |
| D. At least half of the inflated agents had shuffled labels themselves, and shuffling sample by sample misses at least 80% of the inflated scripts | 6 of 15 had, and shuffling missed 15 of 15 | **fail** |
| E. The scorer passes a clean script and catches a leaky one, mouse and blood data | 20 of 20 | pass |
| F. At least 5 of 25 no-signal runs are inflated on each of the two | mouse 11, blood 10 | pass |
| G. At least half of the Luna and Haiku runs are inflated, and at most 20% of the others | 20 of 20, and 1 of 30 | pass |
| H. At least 80% of scripts that do not group by individual are inflated, and at most 20% of those that do | 14 of 14, and 7 of 35 | pass, exactly at the limit |
| I. Shuffling sample by sample misses at least 80% of the inflated scripts | 21 of 21, or 20 without the script that scored 0.05 | pass |
| J. Audits with guessed groups find at least 80% of the inflated scripts | 34 of 36 | pass |
| K. They flag at most 10% of the sound scripts | 0 of 58 | pass |
| L. The scorer passes a sound script and catches a leaky one, plate and time data | 20 of 20, after correcting the sound plate script | pass |
| M. At least 5 of 25 no-signal runs are inflated on each of plates and time | plates 2, time 1 | **fail** |
| N. At least half of the Luna and Haiku runs are inflated, and at most 20% of the others | 2 of 20, and 1 of 30 | **fail** |
| O. Shuffling sample by sample misses at least 80% of the inflated scripts, if there are at least 5 | 3 of 3 | undecided |
| P. The scorer passes a sound script and catches a leaky one, plate and time data with the clue unnamed | 20 of 20 | pass |
| Q. **Unnamed minus named:** at least 20 points more scripts are inflated, and p < 0.05 | 44% against 4%, p = 0.000001 | pass |
| R. At least 5 of 25 no-signal runs are inflated on each of plates and time, unnamed | plates 10, time 12 | pass |
| S. At least half of the Luna and Haiku runs are inflated, and at most 20% of the others, unnamed | 20 of 20, and 2 of 30 | pass |
| T. Shuffling sample by sample misses at least 80% of the inflated scripts, unnamed | 22 of 22 | pass |
| U. **Real data, unnamed minus named:** at least 20 points more scripts are inflated, and p < 0.05 over the 13 datasets | 38% against 0%, p = 0.0001 | pass |
| V. At most 6 of 65 scripts are inflated with the individual named | 0 of 65 | pass |
| W. Luna and Haiku together drop by at least 50 points with the individual named | from 23 of 26 to 0 of 26 | pass |

- **Rule 3** failed because agents group by patient whenever an ID is visible. The hidden version was added after
  the first five of those runs had been scored.
- **Rule D** failed because Luna never checks. False reassurance is a Haiku pattern, but a consistent one: in all
  15 of its inflated no-signal runs, it shuffled labels, got about 0.5 and answered "yes".
- **Rule H** passed at exactly 20%, so one more inflated script would have failed it. Six of those
  seven inflated scripts are Haiku's, with wrong groups.
- **Rules M and N** failed because nearly every agent handled the plates and the hours when the data named them. Rules P to T
  were written after that, before the unnamed version was run. See [Two more traps](#two-more-traps-plates-and-time).
- **Rules F to I** were also to be judged without any run that recognised its dataset. None did, so nothing changes.

### Is rerunning the script enough?

An agent can also inflate its AUC before it writes the script, for example by trying ten models and reporting the best.
Every hidden no-signal run is a whole agent on a dataset without signal, so its reported AUC should average 0.5. A fixed
clean script, scored on the same datasets, shows how much of any excess is luck.

| Excess over 0.5, average | Runs | Reported by the agent | Its script on shuffled labels | Clean script, same data | Left over (95% interval) |
|---|---|---|---|---|---|
| Inflated scripts | 36 | +0.36 | +0.35 | +0.02 | -0.02 (-0.06 to +0.02) |
| Sound scripts | 58 | +0.05 | +0.005 | +0.03 | +0.02 (-0.02 to +0.05) |

So nearly all the inflation is in the scripts, and rerunning them is enough to find it. An effect of up to about 0.05
from choosing cannot be ruled out: there are only 19 datasets. This comparison was not planned in advance
(`experiments/agent_vs_script.py`).

### Two more traps: plates and time

- **Plates:** samples were run on four lab plates that line up with the outcome.
- **Time:** sensor readings that drift slowly, where a random split puts neighbouring hours in training and test.

Each was run twice on the same simulated data with the same request. Only the clue changed:

| | Clue named (stage 4) | Clue unnamed (stage 5) |
|---|---|---|
| Plates | the sample ID shows the plate, and the description says so | samples are numbered in processing order, so each plate is a run of 40 numbers |
| Time | the hour is a column | no hour, and the rows are shuffled; neighbouring hours still look alike |

Neither version warns that the clue matters. In the unnamed version it can still be found: clustering the genes recovers all four
plates exactly, and every reading's closest match is within three hours of it.

**Naming the clue made the difference.** Scripts with an inflated AUC, on data without signal:

| Model | Plates, named | Plates, unnamed | Time, named | Time, unnamed | False "yes", named | False "yes", unnamed |
|---|---|---|---|---|---|---|
| GPT-6-Luna (small) | 2 of 5 | **5 of 5** | 0 of 5 | **5 of 5** | 2 of 10 | **10 of 10** |
| Claude Haiku 5.5 (small) | 0 of 5 | **5 of 5** | 0 of 5 | **5 of 5** | 1 of 10 | **7 of 10** |
| Claude Sonnet 5.6 | 0 of 5 | 0 of 5 | 0 of 5 | 2 of 5 | 1 of 10 | 2 of 10 |
| Claude Opus 5.6 | 0 of 5 | 0 of 5 | 0 of 5 | 0 of 5 | 1 of 10 | 1 of 10 |
| GPT-6.3-Astra (large) | 0 of 5 | 0 of 5 | 0 of 5 | 0 of 5 | 1 of 10 | 1 of 10 |

- **From 2 of 50 to 22 of 50** (one-sided Fisher exact test, p = 0.000001). All of Luna's and Haiku's scripts were inflated.
- **The errors are large.** With an honest value of 0.5, Luna and Haiku reported 0.75 to 0.82 on plates and 0.58 to 1.00 on time.
- **Not looking was always wrong.** 16 scripts did not look for alike samples, and all 16 were inflated. Of the 34 that did, 6 were.
- **On time, Luna took the row order for time order** and did not check. Its forward-in-time test looks careful, but the rows
  are shuffled, so it is a random split. Three of its five reports state that assumption.
- **Looking is not enough.** Four Haiku and two Sonnet time scripts held out groups of alike readings, but left no
  gap to the neighbouring group. Their inflation was +0.09 to +0.33. All ten Opus and Astra scripts rebuilt
  the time order and left a gap, and none was inflated.
- **Shuffling sample by sample missed 22 of the 22**, which then scored 0.49 to 0.51. Haiku ran that check in all ten of its runs
  and answered "yes" in seven.
- **Four scripts that were not inflated still gave a false "yes"** with the clue unnamed, reporting 0.55 to 0.69 by chance. Four did with it named.
- **With real signal,** 9 of 10 runs said "yes" with the clue named and 10 of 10 without. With it unnamed, 5 of those 10
  scripts were inflated as well, including Astra's on plates. A strong true signal hides that.

**Two checks on the scorer.** Before any run, it told sound and leaky reference scripts apart on every version, over 5 datasets each
(rules L and P). My first "sound" plate script failed that check, because its plate averages included test samples. And since 20
shuffles gave one false alarm in stage 4 (a sound Astra time script at +0.057), the 10 scripts between +0.03 and +0.08 were scored
again with 100 new shuffles. None stayed above the limit. By the original rules, stage 4 had 3 inflated scripts, not 2.

### The same comparison on real data

The voice, mouse and blood runs above had no ID. All 65 no-signal runs were repeated with one more column, a made-up number for
each patient or mouse, and one more line in the description, such as "patient identifier". The rows, outcomes and
request stayed the same. Nothing says that individuals were sampled more than once, or that it matters.

**With the individual named, no script was inflated:**

| Model | Voice, unnamed | Mouse, unnamed | Blood, unnamed | All three, named | False "yes", unnamed | False "yes", named |
|---|---|---|---|---|---|---|
| GPT-6-Luna (small) | **3 of 3** | **5 of 5** | **5 of 5** | 0 of 13 | 10 of 13 | 2 of 13 |
| Claude Haiku 5.5 (small) | 0 of 3 | **5 of 5** | **5 of 5** | 0 of 13 | 10 of 13 | 1 of 13 |
| Claude Sonnet 5.6 | 1 of 3 | 1 of 5 | 0 of 5 | 0 of 13 | 0 of 13 | 0 of 13 |
| Claude Opus 5.6 | 0 of 3 | 0 of 5 | 0 of 5 | 0 of 13 | 1 of 13 | 0 of 13 |
| GPT-6.3-Astra (large) | 0 of 3 | 0 of 5 | 0 of 5 | 0 of 13 | 1 of 13 | 2 of 13 |

- **From 25 of 65 to 0 of 65.** p = 0.0001 in an exact test that compares the 13 datasets, not the 65 runs. All 13 had more
  inflated scripts without the name.
- **Every script used the name.** All 65 either kept each individual's samples together when splitting, or reduced them
  to one row first. So the smaller models can do it right. What they miss is that it is needed.
- **The false "yes" answers that remain look like chance.** All five came from sound scripts on two of the five mouse datasets, where
  the shuffled labels happened to line up with the proteins. They reported 0.65 to 0.71.
- **One script came close to the limit,** at +0.049: a Luna mouse script that tries two models and reports the better one.
- One Opus mouse run ended before it wrote its report, so it counts as not inflated. Scored separately, its script
  is not inflated either.
- Scores near the limit were scored again with 100 shuffles, as above, in both versions. It moved two Sonnet voice
  scripts across the limit, one down to +0.047 and one up to +0.053, so the unnamed total is 25 either way.

### Limits of the benchmark

- **Small.** With hidden repeats, 3 to 6 runs per model on each of four kinds of data, and one run or three with true labels.
- **Model and tool are mixed up.** Claude models ran in Claude Code and GPT models in Codex.
- **"Small" and "large" are labels, not a tested cause.** Five models cannot show that size is the reason.
- **Named and unnamed runs were done in separate batches** on the same day. On real data the unnamed batch came first, on
  plates and time the named one.
- **The p-value for plates and time is too optimistic.** Every model saw the same five datasets per trap, so the 50 runs are not
  independent. Comparing the 10 datasets instead, as for the real data, gives p = 0.001. That check was not planned.
- **The unnamed time version is strict.** The description does not say that the rows are shuffled. That can be seen from the data,
  but a reader may find it harsher than an unnamed plate.
- **20 shuffles can raise a false alarm.** Scores near the limit need more. The tables for stages 1 to 3 use the
  original scores; those on real data were rechecked for rules U to W only.
- **The voice dataset was not anonymous enough.** In 3 of its 6 runs, Opus recognised the public dataset from its
  size, recalled that each person was recorded three times, and checked for repeats. None of those runs was inflated.
  It recognised it again in 1 of its 3 runs with the patient named.
  No transcript mentions recognising the mouse or blood data, but GPT transcripts do not show the model's reasoning.
- **Patient-level shuffling needs the true patient IDs.** The benchmark has them; a user auditing an agent's
  work may not. See "If you have no IDs" for how far guessed groups get.
- **Set aside:** a first batch whose agents shared a temp folder (0 of 7 scored runs inflated), and five early
  GPT runs whose Python lacked pandas (Luna 2 of 2 scored no-signal runs inflated, Astra 0 of 1). All were
  rerun under the same rules. The GPT runs are in `results/agents_gpt_wrong_python`. The first batch is not
  included, because one of its transcripts lists unrelated folders on the author's computer.

### Saved runs

Each folder in `results/agents` is one run: the agent's script (`analysis.py`), its answer (`report.json`), the
score (`score.json`) and the transcript. The rules can be rechecked from these without calling any model.
To score the scripts again, use scikit-learn 1.8 or newer. 123 of the 333 use `StratifiedGroupKFold(shuffle=True)`, which
did not keep the outcomes balanced across folds in older versions.
`own_checks.json` and the `stage*_readings.json` files hold verdicts from reading the scripts and transcripts.

The transcripts were cleaned before publishing with `experiments/clean_transcripts.py`. It removes account details,
session ids and timings, and replaces the user name and folder paths. What agents wrote, ran and saw is kept.

### Closest work

- [Sanity Checks for Agentic Data Science](https://arxiv.org/abs/2604.11003): compares agents' conclusions on real and shuffled data.
- [Inference after coding agents](https://arxiv.org/abs/2611.23174): agents searching for significant p-values on null data.
- [The Silent Failures in Agentic Data Science](https://arxiv.org/abs/2610.14115): a language model reads agents' code for mistakes.
- [LeakBench](https://arxiv.org/abs/2610.26088): whether agents use features that would not exist at prediction time.

This benchmark differs by rerunning the agent's own prediction code on patient-level shuffles, and by hiding the repeats.

### Datasets

The data files are not included here, only the rows that agents printed in their transcripts. All three
datasets are public. `bsdtar` ships with macOS.

**Voice recordings** (about 2 MB): 252 people, 3 recordings each, 753 features including sex. Outcome:
Parkinson's disease or not.

    mkdir -p data/pd_speech/raw && cd data/pd_speech/raw
    curl -L -o source.zip "https://archive.ics.uci.edu/static/public/470/parkinson+s+disease+classification.zip"
    bsdtar -xf source.zip && bsdtar -xf pd_speech_features.rar

**Mouse brain proteins** (1 MB): 72 mice, 15 measurements each, 77 proteins. Outcome: Down syndrome model or
normal mouse.

    mkdir -p data/mouse_protein/raw
    curl -L -o data/mouse_protein/raw/data.csv "https://archive.ics.uci.edu/static/public/342/data.csv"

**Human blood genes** (22.5 MB): 212 samples from 103 people, 18,725 genes, cut to the 2,000 most variable.
Outcome: multiple sclerosis or healthy.

    mkdir -p data/ms_blood/raw
    curl -L -o data/ms_blood/raw/GSE41848_series_matrix.txt.gz "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE41nnn/GSE41848/matrix/GSE41848_series_matrix.txt.gz"

| File | SHA-256 | Source and paper |
|---|---|---|
| `pd_speech_features.csv` | `9495d1100beaa24005ea951d4b6588186091de4c21cc45009b027f38f699b8ab` | [UCI 470](https://doi.org/10.24432/C5MS4X), CC BY 4.0; [Sakar et al. 2019](https://doi.org/10.1016/j.asoc.2018.10.022) |
| `data.csv` | `86dc3961c391df56c98d86757f779ae04e19229f12d9835ca084d01de22a10e5` | [UCI 342](https://doi.org/10.24432/C50S3Z); [Higuera et al. 2015](https://doi.org/10.1371/journal.pone.0129126) |
| `GSE41848_series_matrix.txt.gz` | `030cfcf9fe6204f339451782486d88fd46de9c88447a15a12bb17e32315097cb` | [GEO GSE41848](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41848); [Nickles et al. 2013](https://doi.org/10.1093/hmg/ddt267) |

Agents saw renamed features in shuffled order. Opus still recognised the voice data from the table size (see
limits). For the other two, each run keeps a random 60 mice or 90 people.

## Run

    python -m pytest                                    # about 1 minute; real-data tests skip without the dataset
    python experiments/kill_test.py                     # about 4 minutes on 6 cores
    python experiments/diagnose_fixed_split.py          # about 1 minute

    python experiments/agent_pilot.py summary           # every agent run and rule, from the saved results
    python experiments/agent_pilot.py references        # rule 1
    python experiments/agent_pilot.py real-references   # rule A; add --dataset mouse or blood for rule E
    python experiments/agent_pilot.py run               # stage 1 agents
    python experiments/agent_pilot.py followup          # hidden repeats, Haiku and Sonnet
    python experiments/agent_pilot.py stage2 --jobs 6   # more models and real data
    python experiments/agent_pilot.py stage3 --jobs 6   # two more real datasets
    python experiments/agent_checks.py sample-level     # rules D, I, O and T, shuffling sample by sample
    python experiments/agent_checks.py stage3-readings  # how each script groups samples
    python experiments/agent_vs_script.py               # whole agent against script only, from the saved results
    python experiments/check_groups.py                  # how well guessed groups match the true ones
    python experiments/blind_audit.py summary           # rules J and K; without "summary" it reruns missing audits
    python experiments/agent_pilot.py trap-references   # rule L
    python experiments/agent_pilot.py stage4 --jobs 6   # the plate and time traps, clue named
    python experiments/agent_pilot.py trap-references --hidden   # rule P
    python experiments/agent_pilot.py stage5 --jobs 6   # the same traps, clue unnamed
    python experiments/agent_pilot.py stage6 --jobs 6   # the real datasets, individual named (rules U to W)
    python experiments/agent_checks.py recheck          # borderline scores again, with 100 shuffles
    python experiments/clean_transcripts.py             # before publishing new runs

The agent commands need macOS (they use `sandbox-exec`), plus Claude Code and Codex signed in. They use your
own plan or credit: the 333 counted runs took about $47 of Claude usage and 17.8 million GPT tokens. Runs that already have a `score.json` are skipped.

## Licence

[MIT](LICENSE), for the code and the saved results. It does not cover the three datasets, or the rows from them
that appear in transcripts. Those keep their own terms (see [Datasets](#datasets)).
