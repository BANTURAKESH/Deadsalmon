# How well does deadsalmon work?

[Back to the library](../README.md)

In short:

- With the right `groups`, it caught every strong leak from feature selection or from patients shared by training and test data, and flagged sound
  pipelines in about 5% of audits. Two exceptions: a feature that encodes the label is never seen, and a fixed split with many shuffles, or a
  slowly changing time series, is flagged more often.
- Without IDs it can expose a leak but never clear a pipeline, because weak repeats go unnoticed and still inflate scores.
- For scores other than AUC, everything depends on what you call chance. With `groups`, use a cross-validation that you trust as it is.

Contents: [known leaks](#known-leaks-on-simulated-data) · [shuffles, splits and time series](#more-shuffles-and-fixed-splits) ·
[other scores](#scores-other-than-auc) · [how often repeats are noticed](#how-often-repeats-are-noticed) · [guessing the groups](#guessing-the-groups) ·
[AI agents' scripts](#on-scripts-written-by-ai-agents) · [bioLeak](#compared-with-bioleak-041-r) · [versions](#which-version-produced-what)

Every number comes from a script in `experiments/` and is saved in `results/`. Only the first section, and the check of 94 agent scripts,
had limits that were set in advance. Everything else was measured afterwards, often because a review asked for it.

## Known leaks on simulated data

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

## More shuffles and fixed splits

**More shuffles do not fix a fixed split, they make it worse.** They measure its small offset ever more precisely, and
then flag it. A sound pipeline on 600 simulated tables without signal (`experiments/many_shuffles.py`):

| Flagged, should be about 5% | 20 shuffles | 100 | 400 | 1,600 |
|---|---|---|---|---|
| One fixed split | 6.0% (36) | 9.5% (57) | 18.2% (109) | 28.5% (171) |
| The same, with `min_inflation=0.02` | 6.0% (36) | 5.3% (32) | 2.5% (15) | 1.2% (7) |
| Changing splits | 5.0% (30) | 4.7% (28) | 5.0% (30) | 5.0% (30) |
| The same, with `min_inflation=0.02` | 5.0% (30) | 2.5% (15) | 0% (0) | 0% (0) |

**`min_inflation=0.02` helps only with many shuffles.** Since 0.2.0 it asks for an *average* excess of at least 0.02. With 20 shuffles of a
small table, an excess that is clear enough to be flagged is already larger than that, so nothing changes.

**Harder cases, all without a leak** (`experiments/harder_cases.py`, 400 simulated tables per row, 20 shuffles). Small tables and real signal
make little difference. Slow changes over time do, because rotated labels that drift are not independent of each other:

| Sound pipeline | Flagged, should be about 5% | With `min_inflation=0.02` | With 0.05 |
|---|---|---|---|
| 10 people per class, one fixed split | 5.0% (20) | 20 | 18 |
| The same, changing splits | 3.5% (14) | 14 | 14 |
| 20 people per class with real signal, one fixed split | 6.8% (27) | 27 | 7 |
| The same, changing splits | 4.8% (19) | 19 | 8 |
| Forecast with `order`, no memory | 5.5% (22) | 4 | 0 |
| Forecast, slow changes (each step keeps 95% of the last) | 11.0% (44) | 44 | 30 |
| Forecast, slower changes (98%; 392 tables) | 16.8% (66) | 66 | 65 |
| Forecast, no memory, against a trusted forecast | 5.8% (23) | 0 | 0 |
| Slow changes, against a trusted forecast | 10.5% (42) | 42 | 17 |
| Slower changes, against a trusted forecast (380 tables) | 12.6% (48) | 48 | 41 |

So no margin that we tried makes `order` safe for slow changes. With a fixed chance level, these flags give "cannot tell", because daily cycles and
differences between individuals can cause them as well. In the last three rows, `chance` is another sound forecast that starts 50 steps later.
Those flags are called "inflated", so **slow changes still cause about twice as many false alarms as promised, even with a trusted forecast.**

## Scores other than AUC

`chance` must be the score that a *sound* pipeline gets without signal. For F1, average precision, accuracy with unequal classes, R² and
errors, that depends on the data and on the model. We tried three baselines on 200 simulated tables per case, with 20 shuffles
(`experiments/other_scores.py`):

- **dummy**: a model that ignores the features, which this project recommended before 0.2.0;
- **trusted**: a sound cross-validation with the same model and score, `chance=trusted`. This is what the library recommends;
- **shuffled rows**: the same cross-validation after shuffling the rows of `X`, so that they say nothing about the labels. This was our first idea.

Each cell shows how many of the 200 **sound pipelines / small leaks** were flagged. The first number should be about 10, and 4 to 16 is what chance
gives. The second should be high. For independent rows, the small leak is choosing 20 of 40 features before the split. For repeats, it is
splitting 10 of the 50 people between training and test data:

| Score | Independent rows: dummy | shuffled rows | trusted | Repeats, with `groups`: dummy | shuffled rows | trusted |
|---|---|---|---|---|---|---|
| AUC | 14 / 200 | 13 / 200 | 8 / 200 | 7 / 186 | 11 / 162 | 13 / 198 |
| Balanced accuracy | 11 / 200 | 15 / 200 | 12 / 199 | 3 / 193 | 9 / 175 | 10 / 196 |
| Accuracy | 0 / 0 | 13 / 200 | 7 / 200 | 0 / 0 | 70 / 187 | 12 / 138 |
| F1 | 200 / 200 | 11 / 190 | 12 / 196 | 200 / 200 | 0 / 110 | 9 / 192 |
| Macro F1 | 200 / 200 | 14 / 198 | 11 / 198 | 190 / 200 | 4 / 143 | 9 / 192 |
| Average precision | 200 / 200 | 13 / 200 | 10 / 200 | 200 / 200 | 17 / 191 | 12 / 196 |
| R² | 0 / 0 | 9 / 200 | 6 / 200 | 0 / 0 | 3 / 107 | 7 / 159 |
| Absolute error, negative | 0 / 0 | 11 / 200 | 6 / 200 | 0 / 0 | 2 / 108 | 5 / 187 |
| Root squared error, negative | 0 / 0 | 9 / 200 | 5 / 200 | 0 / 0 | 1 / 110 | 7 / 180 |

The first six rows have 20% cases. With 50% cases the dummy is as wrong for F1, macro F1 and average precision, and fine for accuracy. Larger leaks were
caught in all 200 tables with the shuffled rows or the trusted score.

- **Never use a dummy model for F1, macro F1 or average precision.** It flags nearly every sound pipeline. For accuracy with 20% cases, R² and
  errors it does the opposite and hides small leaks. The audit then usually warns that scores are below chance.
- **The trusted score was right in both settings, with the same number of folds.** It was the audited sound pipeline itself with new folds. See the next table.
- **With independent rows, shuffling the rows of `X` works too.** With repeats it can be wrong. Accuracy at 20% cases was flagged for 70 of 200 sound
  pipelines, and average precision a little too often (17 of 200, and 20 with 50% cases). For F1 and R² the baseline was too high instead,
  which hides small leaks. AUC and balanced accuracy were fine. The likely reason, which we did not test, is that single rows no longer belong to
  a person, so the baseline learns from more independent rows than the pipeline does. That is why the library does not offer it.
- With the trusted score, 177 of the 3,000 audits of sound pipelines with repeats were flagged (5.9%), and 129 of 3,000 with independent rows (4.3%).
  The highest single count was 20 of 200.
- For accuracy with two classes, balanced accuracy with the default of 0.5 avoids all this.

The trusted score needs the groups too. Let it use them from outside, one value per row in the order of `y`:

```python
def trusted(X, y):
    return cross_val_score(model, X, y, groups=patient, cv=StratifiedGroupKFold(5), scoring="average_precision").mean()

audit(pipeline, X, y, groups=patient, chance=trusted)
```

### The baseline needs the same folds

Here the audited pipeline and the trusted one are the same sound code, and only the number of folds differs. Every flag is a false alarm. Flagged of 200
tables, with the average excess (`experiments/other_scores.py folds`):

| Setting | Score | 5 folds against 5 | 10 against 5 | 5 against 10 |
|---|---|---|---|---|
| Repeats, 20% cases | AUC | 10 (+0.002) | 5 (-0.002) | 16 (+0.003) |
| Repeats, 20% cases | Balanced accuracy | 11 (+0.001) | 9 (0.000) | 10 (+0.001) |
| Repeats, 20% cases | Accuracy | 9 (0.000) | 4 (-0.005) | 34 (+0.005) |
| Repeats, 20% cases | F1 | 11 (+0.001) | 3 (-0.006) | 17 (+0.008) |
| Repeats, 20% cases | Macro F1 | 8 (+0.001) | 1 (-0.006) | 29 (+0.007) |
| Repeats, 20% cases | Average precision | 9 (0.000) | 192 (+0.053) | 0 (-0.054) |
| Repeats, a number | R² | 10 (-0.007) | 0 (-0.804) | 194 (+0.765) |
| Repeats, a number | Absolute error, negative | 3 (-0.002) | 10 (+0.002) | 5 (-0.003) |
| Repeats, a number | Root squared error, negative | 3 (-0.002) | 88 (+0.025) | 1 (-0.026) |
| Independent rows, 20% cases | AUC | 11 (-0.001) | 14 (-0.001) | 9 (0.000) |
| Independent rows, 20% cases | Balanced accuracy | 8 (0.000) | 7 (0.000) | 11 (0.000) |
| Independent rows, 20% cases | Accuracy | 7 (0.000) | 11 (+0.001) | 14 (-0.001) |
| Independent rows, 20% cases | F1 | 11 (0.000) | 0 (-0.010) | 28 (+0.009) |
| Independent rows, 20% cases | Macro F1 | 9 (0.000) | 1 (-0.005) | 26 (+0.005) |
| Independent rows, 20% cases | Average precision | 10 (0.000) | 198 (+0.050) | 0 (-0.049) |
| Independent rows, a number | R² | 14 (-0.001) | 1 (-0.067) | 100 (+0.065) |
| Independent rows, a number | Absolute error, negative | 14 (-0.001) | 29 (+0.007) | 1 (-0.009) |
| Independent rows, a number | Root squared error, negative | 10 (0.000) | 93 (+0.019) | 0 (-0.020) |

**With other folds, sound pipelines are flagged far too often in one direction**: average precision in 163 to 198 of 200 tables, R² in 100 to 194 and root
squared error in 88 to 93. In the other direction the scores lie below the baseline by as much, which can hide a leak of that size; we did not run leaky pipelines to
confirm it. More folds mean larger training sets and smaller test sets, and these scores depend on both. AUC and balanced accuracy hardly change. The saved file also has 50% cases.

### Checking the trusted score

Do not pass the pipeline under test as `trusted`: its leaks would cancel out. If `trusted` has a leak of its own, that part cancels out as well. With
two classes you can check it first: score it with `roc_auc` and audit that, which needs no baseline.

All tables here have 150 rows, with equal numbers of rows per person, and one kind of linear model. Other data and models can differ.

## How often repeats are noticed

`find_groups` looks for rows that are far more alike than unrelated rows. Real repeats can be less alike than that and still inflate a score.
Here 40 people have 4 rows each and there is no signal. "Share" is how much of each feature's variance belongs to the person. The pipeline splits
single rows, and its true inflation is measured with the IDs (`experiments/repeat_detection.py`; noticed in 200 tables, inflation as the
average over the first 50):

| Share | 50 features | 200 | 500 | 2,000 |
|---|---|---|---|---|
| 5% | 0 noticed, +0.04 | 0 noticed, +0.05 | 0 noticed, +0.06 | 0 noticed, +0.07 |
| 10% | 0 noticed, +0.07 | 0 noticed, +0.09 | 0 noticed, +0.11 | 198 noticed, +0.12 |
| 15% | 0 noticed, +0.10 | 0 noticed, +0.14 | 0 noticed, +0.15 | 200 noticed, +0.18 |
| 20% | 0 noticed, +0.12 | 0 noticed, +0.17 | 198 noticed, +0.19 | 200 noticed, +0.23 |
| 30% | 0 noticed, +0.17 | 171 noticed, +0.23 | 200 noticed, +0.27 | 200 noticed, +0.30 |
| 40% | 0 noticed, +0.21 | 200 noticed, +0.29 | 200 noticed, +0.32 | 200 noticed, +0.37 |
| 60% | 200 noticed, +0.29 | 200 noticed, +0.38 | 200 noticed, +0.41 | 200 noticed, +0.45 |

**Weak repeats go unnoticed while they still add about 0.2 to an AUC.** With 50 features they were never noticed at a share
of 40%, or +0.21 on average. With the IDs, the leak was flagged in 36 of 50 tables in the first cell and in at least 49 of 50 in all others. That is why an audit
without `groups` now says "cannot tell" even when it sees no repeats. Version 0.1.0 said "no inflation found" for the unnoticed ones, with an
upper limit that was far too low.

Other models gain more or less from the same repeats, so read the inflation as an example.

## Guessing the groups

**Do not check a pipeline with the same guess that it was built on.** If it keeps the guessed groups together, the audit moves labels
between those same groups and finds nothing, whether the guess is right or not. One simple model, on two tables without signal per dataset
(`experiments/guessed_groups_fix.py`):

| | Individuals whose samples all share one guessed group | Inflation, splitting single rows | Keeping the guessed groups together | The same, as an audit with the guess sees it | Keeping the true individuals together |
|---|---|---|---|---|---|
| Brain genes | 81-84% | +0.29, +0.29 | +0.01, -0.01 | -0.01, +0.03 | -0.02, -0.02 |
| Blood chemistry | 96-97% | +0.09, +0.08 | +0.01, -0.01 | +0.01, +0.01 | +0.01, -0.01 |
| Heart recordings | 61-62% | +0.09, +0.11 | +0.01, +0.02 | 0.00, +0.01 | 0.00, +0.01 |
| Blood genes | 94% | +0.21, +0.20 | +0.03, +0.02 | 0.00, -0.01 | +0.03, +0.01 |
| Voice | 41% | +0.12, +0.14 | +0.04, +0.05 | 0.00, 0.00 | -0.01, +0.01 |
| Drug-treated cells | 16% | +0.19, +0.18 | +0.06, +0.05 | 0.00, -0.01 | 0.00, 0.00 |
| Mouse proteins | 32-52% | +0.36, +0.35 | +0.11, +0.08 | +0.01, -0.01 | +0.02, +0.02 |
| Womb cells | 0% | +0.30, +0.31 | +0.26, +0.25 | 0.00, 0.00 | -0.02, +0.03 |

So the guess is a good way to find a leak and only a partial way to fix one. To fix it, get the real IDs.

**Repeats were seen in all 42 tables below, and in none of the same tables cut to one sample per individual**
(`experiments/compare_groups.py`). Voice counts once, because each of its tables has the same rows.

| Data | Tables | True pairs joined | Joined pairs that are true |
|---|---|---|---|
| Simulated | 6 | 100% | 85% |
| Blood chemistry | 5 | 95% | 71% |
| Blood genes | 5 | 94% | 88% |
| Brain genes | 5 | 83% | 86% |
| Mouse proteins | 5 | 74% | 95% |
| Heart recordings | 5 | 64% | 57% |
| Voice | 1 | 56% | 60% |
| Drug-treated cells | 5 | 34% | 65% |
| Womb cells | 5 | 14% | 72% |

The first version missed the mouse data completely and was fixed after that, so mouse is not an untouched test. The five newer datasets (brain, heart,
drugs, chemistry, womb) came after the method of 0.0.1 was settled, and 0.1.0 changed the guess on womb cells only. The guess needs at least 20 rows
and 20 features, checks at most 5,000 rows, and cannot tell repeats from rows that share a batch, a tissue or a cell type. If the outcome differs
between rows that look like repeats, those rows can only be shuffled one by one. `audit` then says how many.

**It comes close to the best that simple clustering can do with the true answer in hand, without needing it.** Average F1 for joining
the right pairs, on the same tables:

| | Simulated | Voice | Mouse | Blood | Brain | Heart | Drugs | Chemistry | Womb | False alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| `find_groups` | 0.92 | 0.58 | 0.83 | 0.91 | 0.84 | 0.60 | 0.44 | 0.81 | 0.24 | 0 of 42 |
| Join rows with correlation above 0.3 | 1.00 | 0.01 | 0.03 | 0.01 | 0.02 | 0.01 | 0.01 | 0.01 | 0.09 | 31 of 42 |
| Above 0.5 | 0.00 | 0.01 | 0.03 | 0.06 | 0.12 | 0.01 | 0.01 | 0.04 | 0.09 | 31 of 42 |
| Above 0.7 | 0.00 | 0.11 | 0.04 | 0.06 | 0.09 | 0.05 | 0.02 | 0.02 | 0.00 | 16 of 42 |
| Above 0.9 | 0.00 | 0.01 | 0.62 | 0.00 | 0.00 | 0.02 | 0.19 | 0.00 | 0.00 | 0 of 42 |
| Removed, above 0.3 | 0.47 | 0.01 | 0.03 | 0.85 | 0.81 | 0.02 | 0.01 | 0.07 | 0.01 | 22 of 42 |
| Removed, above 0.5 | 0.00 | 0.26 | 0.03 | 0.07 | 0.24 | 0.26 | 0.03 | 0.00 | 0.00 | 8 of 42 |
| Removed, above 0.7 | 0.00 | 0.04 | 0.74 | 0.00 | 0.00 | 0.02 | 0.20 | 0.00 | 0.00 | 0 of 42 |
| Average-linkage clustering, best cut * | 1.00 | 0.38 | 0.65 | 0.49 | 0.46 | 0.18 | 0.30 | 0.19 | 0.33 | not tested |
| Removed, clustering, best cut * | 1.00 | 0.45 | 0.80 | 0.96 | 0.86 | 0.52 | 0.42 | 0.82 | 0.26 | not tested |

"Removed" means that 10 patterns shared by all rows are taken out first, which `find_groups` also does. **That one step explains most of its
lead.** What is left is that it needs no setting: the best fixed limit differs from dataset to dataset, and a limit that is too low raises false alarms.
The rows marked * pick their setting for each table with the true answer, which nobody could do in practice. With that help, clustering is
a little better on blood, brain, chemistry and womb, and worse on voice, mouse, heart and drugs. On womb cells, clustering without the extra step does
best (0.33), and no method does well.

**False alarms, and a few individuals with many rows each** (`experiments/false_alarms.py`, 200 new simulated tables per row and 500 features).
Version 0.0.1 missed tables with few individuals and took unrelated rows of rare 0/1 values for repeats. 0.1.0 fixed both when there are
hundreds of columns, at a price. 0.2.0 gives the same counts as 0.1.0:

| Tables where repeats were seen, of 200 | 20 rows | 30 | 40 | 60 | 100 | 200 |
|---|---|---|---|---|---|---|
| Unrelated rows, 0.0.1 | 0 | 15 | 7 | 0 | 0 | 0 |
| Unrelated rows, 0.1.0 | 0 | 5 | 0 | 0 | 0 | 0 |
| Unrelated rows, features that move together, either version | 0 | 0 | 0 | 0 | 0 | 0 |
| Unrelated rows, 0/1 columns with 3% ones, 0.0.1 | 166 | 200 | 200 | 200 | 200 | 200 |
| Unrelated rows, 0/1 columns with 3% ones, 0.1.0 | 3 | 0 | 0 | 0 | 0 | 0 |
| Unrelated rows, only 40 0/1 columns with 15% ones, 0.0.1 | 82 | 7 | 11 | 8 | 5 | 6 |
| Unrelated rows, only 40 0/1 columns with 15% ones, 0.1.0 | 46 | 6 | 1 | 10 | 3 | 8 |
| Unrelated rows, 15% of them from a different class, 0.0.1 | 200 | 6 | 1 | 0 | 0 | 0 |
| Unrelated rows, 15% of them from a different class, 0.1.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Unrelated rows from 4 tissues, 0.0.1 | 174 | 4 | 0 | 0 | 0 | 0 |
| **Unrelated rows from 4 tissues, 0.1.0** | 170 | 177 | 177 | 193 | 197 | 200 |
| 3 to 10 people with 20 rows each, 0.0.1 | | | | 0 | 0 | 4 |
| 3 to 10 people with 20 rows each, 0.1.0 | | | | 200 | 200 | 200 |

**The price is the tissue row.** Without IDs, 20 rows from one tissue look the same as 20 rows from one person, so 0.1.0 warns about both and says
"cannot tell". Pass `check_groups=False` if every row is a different individual.

The higher bar for tables under 60 rows was chosen on simulated tables like these, though not on these ones. The simulated people are easy to
tell apart. Real ones can still be missed.

## On scripts written by AI agents

The agents of the [benchmark](BENCHMARK.md) left scripts for data without signal. We audited 144 of them twice, with the true IDs and with guessed
groups. They cover 29 different tables: 6 simulated and 23 real ones, 3 of which are the same voice recordings with other labels. Counts come from
`experiments/blind_audit_split.py`, which reads the saved results of `experiments/blind_audit.py`.

**The guess finds scripts that ignore repeats, and about half of those that tried to handle them and failed.** Inflation below 0.05 is ignored:

| Leaky scripts found with guessed groups | Split single rows | Tried to group samples | All |
|---|---|---|---|
| Stages 1 to 3 (simulated, voice, mouse, blood) | 28 of 28 | 6 of 8 | 34 of 36 |
| Stage 7 (five newer datasets) | 17 of 17 | 6 of 13 | 23 of 30 |
| All | 45 of 45 | 12 of 21 | **57 of 66** |
| Of these, simulated | 11 of 11 | none | 11 of 11 |
| Of these, real | 34 of 34 | 12 of 21 | 46 of 55 |

- **None of the 78 sound scripts was flagged** (95% interval 0% to 5%).
- Six of the nine misses are womb cells, where 4 of 10 were found.
- The limits for the first row were set in advance: at least 80% of the leaky ones and at most 10% of the sound ones. The check of stage 7 and the split by
  kind of script were not planned. Readers had noted the kind for 99 of the 144 scripts. The rest count as "tried" if their code has a grouping step.
- On voice and mouse data the guess also understated most leaks, for example +0.18 instead of +0.24.
- These are guesses of 0.0.1, with 0.1.0 for womb cells. With 0.0.1 throughout, stage 7 had 25 of 30, and 8 of 13 that tried.

**False alarms on real data, without a limit.** By default `audit` flags any clear excess, however small:

| Scripts | Audited with | Flagged | 95% interval |
|---|---|---|---|
| 113 scripts on real data that were given the individual | true IDs | 5 (4%) | 2% to 10% |
| 78 sound scripts that were not | guessed groups | 15 (19%) | 12% to 29% |
| The same 78 | true IDs | 26 (33%) | 24% to 44% |

- The first row is the best evidence on real data for the promised 5%. The five excesses are +0.01 to +0.04. Two were tried
  again with 100 other shuffles, and one of them was gone.
- In the other rows, "sound" only means a true inflation below 0.05. Many of these scripts guessed the groups and leak a little, so not every flag
  is false. **To get the behaviour of the first table from `audit(..., groups="inferred")`, pass `min_inflation=0.05`.**
- Several scripts share a table, so the intervals are a little too narrow.

## Compared with bioLeak 0.4.1 (R)

[bioLeak](https://github.com/selcukorkmaz/bioLeak) already swaps labels between whole patients, shuffles within
batch, refits the model on every shuffle, and re-draws stratified folds. Those are not new here.

Both tools ran on the same simulated data, with 20 shuffles each and the same feature selection and model. Two questions can be asked of either tool:
is the real score better than the shuffled ones (`p <= 0.05`), and are the shuffled scores above chance? Only the second points to a leak.

| Case | Tool | Real AUC | Shuffled AUC | p <= 0.05 | Shuffled scores above chance |
|---|---|---|---|---|---|
| Clean | bioLeak | 0.68 | 0.50 | 12 of 24 | 1 of 24 |
| | deadsalmon | 0.70 | 0.50 | 13 of 24 | 0 of 24 |
| Same patient in train and test | bioLeak | 0.88 | 0.79 | 9 of 24 | **24 of 24** |
| | deadsalmon | 0.87 | 0.79 | 10 of 24 | **24 of 24** |
| Genuine strong signal, no leak | bioLeak | 0.99 | 0.51 | 40 of 40 | 1 of 40 |
| | deadsalmon | 0.99 | 0.50 | 40 of 40 | 2 of 40 |
| Features selected before splitting, **not like for like** | bioLeak, given the 20 selected features | 0.97 | 0.50 | 40 of 40 | 3 of 40 |
| | deadsalmon, given all 2,000 and the selection step | 0.97 | 0.96 | 2 of 40 | 40 of 40 |

- **Same input, same answer.** In the first three cases the tools agree on both questions.
- deadsalmon adds the flag. bioLeak reports the shuffled average but does not call it a leak: its last column is our rule applied to its scores.
- deadsalmon can wrap steps outside the model. bioLeak only reruns what is inside its own fitting function, so selection that was done
  before looks like genuine signal to it. Its intended use avoids the leak by selecting inside the folds.
  deadsalmon has the same blind spot if you leave that step out of the function you pass.
- bioLeak also has target-proxy scans and guarded preprocessing, which deadsalmon lacks. Its duplicate detection and
  time-series designs are broader than `find_groups` and `order`, which were added after this comparison and not
  compared.

The table: `python experiments/compare_bioleak.py summary`. To run both tools again: `python experiments/compare_bioleak.py DATA`, then
`Rscript experiments/compare_bioleak.R DATA R_LIBRARY results/compare_bioleak.csv`.

## Which version produced what

| Section | Version | Saved in `results/` |
|---|---|---|
| Known leaks | 0.0.1 | `kill_test.json` |
| More shuffles, harder cases | 0.2.0 | `many_shuffles_0.2.0.txt`, `harder_cases_0.2.0.txt` |
| Other scores | 0.2.0 | `other_scores_0.2.0.txt`, `other_scores_folds_0.2.0.txt` |
| How often repeats are noticed | 0.2.0 | `repeat_detection_0.2.0.txt` |
| Guessing: pipelines built on the guess | 0.2.0, same as the 0.0.1 run but for womb cells | `guessed_groups_fix_0.2.0.txt` |
| Guessing: right pairs, simpler ways | 0.2.0 | `compare_groups_0.2.0.txt` |
| Guessing: false alarms | 0.0.1, 0.1.0 and 0.2.0 | `false_alarms_0.0.1.txt`, `false_alarms.txt`, `false_alarms_0.2.0.txt` |
| AI agents' scripts | 0.0.1, womb cells 0.1.0 | `blind_audit.json`, `blind_audit_stage7.json`, `blind_audit_stage7_womb_0.1.0.json`, `blind_audit_split.txt` |
| bioLeak | 0.0.1 | `compare_nullaudit.csv`, `compare_bioleak.csv`, `compare_bioleak_summary.txt` |

"0.0.1" stands for all work before 0.1.0. **The older results still hold for 0.2.0** (`experiments/compare_versions.py`,
`compare_versions_0.2.0.txt`). Against the last 0.0.1, the guess joins the same rows on all 58 tables that are not womb cells, and on none of
the 8 womb tables. In 40 audits of the simulated data behind "Known leaks" and the bioLeak comparison, every score and flag is equal
to the saved one. What changed since are the verdicts in words, `min_inflation`, and which outcomes have a default for `chance`.
