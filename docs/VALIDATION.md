# How well does deadsalmon work?

[Back to the library](../README.md)

In short:

- With the right `groups`, it caught every strong leak from feature selection or from patients shared by training and test data, and flagged sound
  pipelines in about 5% of audits. Two exceptions: a feature that encodes the label is never seen, and a fixed split with many shuffles, or a
  slowly changing time series, is flagged more often.
- Without IDs it can expose a leak but never clear a pipeline, because weak repeats go unnoticed and still inflate scores.
- For scores other than AUC, everything depends on what you call chance. With the ready-made `trusted_cv`, 5.1% of sound analyses were flagged and every leak was found, but these were easy ones. The table
  under [other scores](#scores-other-than-auc) has smaller leaks.
- With sites or several series, split the baseline as your analysis does. Whole sites or series held out accused nearly every sound analysis in three
  of six designs. With an outcome that changes within a person, hold whole persons out in **both** the analysis and the baseline. If the analysis
  splits single rows, that baseline cleared 68 of 200 leaks, so one of three limits failed.
- With 8 or 10 individuals and folds that never change, up to 22% of sound pipelines were flagged. With 8 or 10 and changing folds it was 4% to 9%, so be careful with fewer than 16.

Contents: [known leaks](#known-leaks-on-simulated-data) · [shuffles, splits and time series](#more-shuffles-and-fixed-splits) ·
[few individuals](#few-individuals) · [other scores](#scores-other-than-auc) · [sites and several series](#sites-several-series-and-changing-outcomes) · [forecasts](#forecasts-that-use-later-outcomes) · [how often repeats are noticed](#how-often-repeats-are-noticed) · [two IDs](#one-individual-with-two-ids) · [guessing the groups](#guessing-the-groups) ·
[AI agents' scripts](#on-scripts-written-by-ai-agents) · [bioLeak](#compared-with-bioleak-041-r) · [similar tools](#earlier-work-and-similar-tools) · [versions](#which-version-produced-what)

Every number in the tables comes from a script in `experiments/` and is saved in `results/`. Limits were set in advance for the first section, the check of 94 agent
scripts, `trusted_cv`, `check_future`, the look-alike IDs and the advice on `chance`. They stand in the scripts or in `PROTOCOL.md`, which enter git together with the results, so
nobody else can verify that they came first. Everything else was measured afterwards, often because a review asked for it. All reviews so far were done
by AI, inside the project. Nobody outside it has repeated the runs.

**How exact are the counts?** Of 200 tables, 10 flags mean a rate between 3% and 9% (95% interval), 20 flags 7% to 15%, and 100 flags 43% to 57%.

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

**What it misses.** The same run had weaker leaks and designs that need more than `groups`. These rows had no limit:

| Case | Null AUC | Flagged | 95% interval |
|---|---|---|---|
| Same patient in train and test, patients hardly differ (1% of the variance) | 0.510 | 7 of 40 | 9% to 32% |
| The same, 3% of the variance | 0.542 | 32 of 40 | 65% to 90% |
| Selection before splitting, from only 25 features | 0.554 | 36 of 40 | 77% to 96% |
| **A feature that encodes the label** (real AUC 0.98) | 0.500 | **0 of 40** | 0% to 9% |
| Signal only from batches (real AUC 0.67), labels moved between all patients | 0.499 | 7 of 100 | 3% to 14% |
| The same, labels moved within a batch (`strata`) | 0.672 | 100 of 100 | 96% to 100% |

The fourth row is a blind spot: shuffling breaks the link between that feature and the label, so nothing is left to see. The last two show why batches need `strata`.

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

**Very skewed features raise false alarms if the folds never change.** The numbers are sound analyses called inflated, of 200 tables each, against `trusted_cv` (`experiments/skewed_folds.py`):

| Rows, features | Model and score | `cv=5` | New folds |
|---|---|---|---|
| 100, 5 normal | least squares, absolute error | 8 | 14 |
| 100, 5 lognormal (log SD 1.5) | least squares, absolute error | 17 | 10 |
| 60, 8 lognormal (log SD 2) | least squares, R² | 21 | 7 |
| 60, 8 lognormal (log SD 2) | ridge, absolute error | 33 | 9 |

An earlier version of this page had only the first two rows and saw no clear difference. An AI review found the others.

### Sorted tables

`cross_val_score(model, X, y, cv=5)` does not shuffle. In a table sorted by site, each fold is then a block of sites. We audited the same analyses on 200 tables without
signal, with 5 sites of 40 people (`experiments/sorted_tables.py`). Each cell: called inflated / no inflation found:

| Score, `chance` | Analysis | `cv=5` | `cv=5`, rows in random order | New shuffled folds |
|---|---|---|---|---|
| AUC, 0.5 | sound, sites differ by 1 SD | **72** / 128 | 12 / 178 | 6 / 185 |
| AUC, 0.5 | sound, by 2 SD | **152** / 48 | 13 / 181 | 7 / 185 |
| F1, `trusted_cv` | sound | **65** / 134 | 6 / 190 | 12 / 177 |
| R², `trusted_cv` | sound | 0 / 1 | 10 / 177 | 14 / 175 |
| R², `trusted_cv` | small leak | 5 / **147** | 196 / 4 | 195 / 5 |
| R², `trusted_cv` | large leak | 200 / 0 | 200 / 0 | 200 / 0 |

- **So shuffle the folds of a sorted table, or its rows.** Both false alarms and missed leaks then go back to normal.
- `audit` looks at whether neighbouring rows are alike. It noticed that in all 200 sorted tables of each kind and in none in random order, and then says so. It cannot see your folds, so the verdict stays
  the same: 147 leaks were still called "no inflation found", with that sentence below.
- An AI review found this problem. The small leak was added after a first run, in which every leak was large enough to be found.

## Few individuals

With few individuals, some shuffles repeat the real labels or nearly do, and folds that never change can fit them by luck. Each number counts pipelines of 400 simulated tables with 10
rows per individual that were called "inflated" (`experiments/few_individuals.py`). About 20 are expected for the sound ones:

| Individuals | Signal | Sound, new folds on every call | Sound, always the same folds | Leaky |
|---|---|---|---|---|
| 6 | none | 24 | **56** | 400 |
| 6 | strong | 15 | 37 | 400 |
| 8 | none | 24 | 39 | 400 |
| 8 | strong | 18 | **82** | 400 |
| 10 | none | 30 | 24 | 400 |
| 10 | strong | 19 | 39 | 400 |
| 16 | none | 10 | 18 | 400 |
| 16 | strong | 23 | 31 | 400 |
| 30 | none | 29 | 26 | 400 |
| 30 | strong | 17 | 19 | 400 |

- **With fewer than about 20 individuals, let the folds change.** Folds that stay the same got up to 82 of 400 sound pipelines flagged (20%). A flag with fewer than 20 individuals says so.
- With new folds, the counts were 10 to 30 of 400 (2.5% to 7.5%).
- **With two classes and 5 individuals or fewer nothing is called inflated,** because the labels can be handed out in fewer than 20 ways. We ran 4: without that rule, 318 of 400 sound pipelines with strong
  signal and the same folds would have been. The price is that the 400 leaky ones get "cannot tell" as well.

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
- For accuracy with two classes, balanced accuracy with `chance=0.5` avoids all this.

### The ready-made baseline

`trusted_cv` makes such a trusted score from a scikit-learn model:

```python
audit(pipeline, X, y, groups=patient, chance=trusted_cv(model, scoring="average_precision", groups=patient))
```

We audited sound and leaky analyses that split their rows in scikit-learn's own way, on 200 simulated tables per case (`experiments/trusted_baseline.py`). Each cell shows
**sound analyses / small leaks / leaks** that were flagged:

| Score | One row per person | 4 rows each | 1 to 7 rows each |
|---|---|---|---|
| Accuracy | 12 / - / 200 | 10 / 200 / 200 | 13 / 200 / 200 |
| F1 | 14 / - / 200 | 9 / 200 / 200 | 10 / 200 / 200 |
| Average precision | 9 / - / 200 | 4 / 200 / 200 | 15 / 200 / 200 |
| R² | 9 / - / 200 | 6 / 200 / 200 | 13 / 200 / 200 |
| Absolute error, negative | 9 / - / 200 | 13 / 200 / 200 | 8 / 200 / 200 |

In all, 154 of 3,000 sound analyses were flagged (5.1%), and at most 15 of 200 in one case (7.5%). The limits, set in advance, were 6.5% and 9%.
**This is the second version.** The first gave each fold the same number of people, not of rows. We stopped it when 20 of 200 sound analyses were flagged for
accuracy with uneven rows (10%; that run was not saved), changed it to balance the rows, and tested it on new tables. The leaks here are easy to find, so this says little about weaker ones.

### Few or uneven individuals with the ready-made baseline

The tables above have 40 people or more, with at most 7 rows each. Here are harder ones: few people with 10 rows each, scored on AUC, and 40 people with 1 to 100 rows each. The baseline is always
`trusted_cv`. The sound analysis that is audited splits its rows in one of three ways. Each cell counts clear excesses in 400 tables without signal, where about 20 are expected
(`experiments/few_individuals_baseline.py`, no limits set in advance):

| Table | The analysis uses `trusted_cv` too | scikit-learn's folds, the same whenever the outcomes are | scikit-learn's folds, people renumbered on every call |
|---|---|---|---|
| 4 individuals | 137, none called inflated | 155, none | 105, none |
| 5 individuals | 62, none | 69, none | 50, none |
| 6 individuals | 26, none | 83, none | 35, none |
| 8 individuals | 29 | **86** | 27 |
| 10 individuals | 36 | **72** | 32 |
| 16 individuals | 21 | 28 | 16 |
| 30 individuals | 24 | 32 | 19 |
| Uneven, F1 | 16 | **65** | **59** |
| Uneven, accuracy | 21 | **55** | **54** |
| Uneven, R² | 9 | **45** | **46** |

- **With two classes and 6 individuals or fewer, nothing is called inflated against a baseline.** The outcomes can be handed out in at most 20 ways, so repeated shuffles look like more evidence than they are.
- **With 8 or 10 individuals, a flag is weaker evidence than it says:** 7% to 9% of sound analyses, and 18% to 22% if the same outcomes always get the same folds.
- **With very uneven people, use `trusted_cv` as the analysis as well.** scikit-learn places the largest groups first, so new numbers for the people hardly change its folds, and 11% to 16% of
  sound analyses were flagged.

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

The tables of `experiments/other_scores.py` have 150 rows, with equal numbers of rows per person, and one kind of linear model. Other data and models can differ.

## Sites, several series and changing outcomes

When `audit` cannot tell, it names a baseline to pass as `chance`. For sites and several series it used to name one that holds out whole sites or series. AI reviews found that this accuses sound
analyses. Now it asks for the design of your own analysis, or for whole persons held out if they are the strata. We followed both on 200 tables without signal per design
(`experiments/follow_the_advice.py`). Each cell counts **sound analyses called inflated / leaky ones called inflated / leaky ones cleared**. The last column is the old advice in the rows
with sites and series, and single rows split in the others:

| Design | `chance=0.5` | The advised baseline | The other baseline |
|---|---|---|---|
| 4 sites with 20% to 80% cases | 0 / 0 / 0 | 8 / 200 / 0 | **200** / 200 / 0 |
| 10 sites of 4 people, equal shares | 0 / 104 / 0 | 15 / 200 / 0 | 0 / 145 / **55** |
| 20 sites of 2 people, equal shares | 0 / 62 / 0 | 11 / 200 / 0 | 0 / 76 / **119** |
| Outcome changes within a person, whole persons held out | 7 / 200 / 0 | 9 / 200 / 0 | **200** / 200 / 0 |
| The same, the analysis splits single rows | 0 / 136 / 0 | 0 / 132 / **68** | 15 / 200 / 0 |
| People differ in how often they have it; the leak is splitting single rows | 0 / 0 / 0 | 10 / 199 / 1 | 0 / 5 / **184** |
| 12 series with equal levels | not possible | 11 / 200 / 0 | 6 / 200 / 0 |
| 12 series, level SD 1 | not possible | 9 / 200 / 0 | **190** / 200 / 0 |
| 12 series, level SD 2 | not possible | 11 / 200 / 0 | **199** / 200 / 0 |

- **One of three limits failed.** The advised baseline had to find at least 95% of the leaks in every design. It found only 132 of 200 where the outcome changes within a person and the analysis splits single
  rows, and 68 were cleared. Such an analysis scores 0.35 below chance without a leak, and that hides one. The trial before the run had shown it, so we expected this.
- **So hold whole persons out in the analysis first.** A baseline that splits single rows found all 200 of those leaks, but it cannot see that splitting rows is itself a leak when people
  differ in how often they have the outcome: it cleared 184 of 200.
- The limit for sound analyses was met. Against the advised baseline 84 of 1,800 sound analyses were called inflated (4.7%, limit 6.5%), and at most 15 of 200 in one design (7.5%, limit 9%). Another
  67 of 1,600 (4.2%) could not be judged, because their scores fell below the baseline's by luck. That leaves out the design that always scores below its baseline.
- With `chance=0.5` no leak was cleared. That limit could not fail, because a clean result with `strata` and a fixed number is now always "cannot tell".
  Nearly all sound analyses then get that answer too.
- With small sites, sound analyses average 0.12 to 0.14 below 0.5. That is why `chance=0.5` misses about half of the leaks or more there.
- The sound forecast trains on the past with a gap and draws new cut points on every call, and so does its baseline. We did not test fixed cut points here. The leak mixes the days.

The limits are not blind: AI reviews had measured similar designs, and we had tried 20 other tables of each. Against a baseline split like the analysis,
the leaks add 0.07 to 0.37 to the AUC, or lower the absolute error by about 0.21, where the outcome drifts with an SD of 1. Smaller ones were not tried.

## Forecasts that use later outcomes

**`check_future` is experimental.** This is its fifth version, each earlier one had a fault that showed only later, and in its last run two of three limits failed by a little.

It first shuffles only the outcomes after a certain time and looks whether earlier predictions move. If none does, or this could not be tried, it looks whether predictions follow the
outcomes that come next, compared with the average of all later ones. We tried it on made-up outcomes that nothing can predict, with simulated series and three real ones: sea
temperatures, CO2 and US economic figures (`experiments/future_changes.py`, 400 tables per row). Each cell is the range over three kinds of model, of 400. The last column
comes from other tables of the same kind (`experiments/future_labels.py`):

| Forecast | Series | Accused, random numbers fixed | Accused, not fixed | A clear excess in `audit` with `order` |
|---|---|---|---|---|
| Trains on the past only | simulated, no memory | 19-25 | 17-33 | 13-31 |
| | simulated, each step keeps 95% of the last | 19-30 | 17-30 | 57-334 |
| | simulated, 98% | 12-27 | 15-27 | 69-375 |
| | sea temperature | 13-24 | 14-28 | 1-58 |
| | CO2 | 15-32 | 15-25 | 2-70 |
| | US economy | 14-30 | 14-28 | 22-349 |
| Folds shuffled in time | simulated, no memory | 400 | **19-24** | 1-9 |
| | simulated, 95% and 98% | 400 | 400 | 400 |
| | US economy | 400 | 400 | 400 |
| | CO2 | 400 | **43-165** | 36-65 |
| | sea temperature | 400 | **37-294** | 48-98 |

- **With fixed random numbers it found every forecast with folds shuffled in time.** Without them it often missed them, down to 19 of 400. Where a series has no memory, such folds do not
  inflate the score, so little is lost there. On CO2 and sea temperature they can.
- **Forecasts that only know the past are accused about as often as intended on average, 5.3% and 5.2%, but two limits failed.** Set in advance, they allowed 7.5% in every group of
  400 tables. The worst reached 8.0% with fixed random numbers and 8.2% without. A check that is wrong in exactly 5% of tables would fail such a limit in about a quarter of runs with 24 groups,
  so this can be chance.

**Several series.** A table holds 2 to 100 rows of each of 5 to 200 series, such as visits of patients, and the features show which series a row is from. 400 tables for each of five
shapes, three kinds of outcome and one or two models (`experiments/future_series.py`):

| Forecast | Accused, of 400 |
|---|---|
| Sound: knows the past of all series, or of its own | 11-27 |
| Sound: predicts the opposite of its series' average so far | 17-38 |
| Sound: whole series held out | 0-20 |
| Sound: whole series held out, folds with balanced outcomes | 5-27 |
| Leaky: single rows in the folds, average of the whole series, or the next outcome, random numbers fixed | 400 |
| Leaky: single rows in the folds, random numbers not fixed | 329-400 |

- Both limits set in advance were met: sound forecasts were accused in 3.8% of tables on average (limit 6%) and 9.5% in the worst group (limit 10%), and every leak with fixed random numbers was found
  (limit 95%).
- With two rows per series, a forecast from the past has no later rows to compare with. The check then stops with an error.

**Where it is known to be wrong: few series, held out whole.** These forecasts are sound, so every one that is accused is a false alarm. Series of 60 rows whose features drift, 30% cases,
a logistic regression that leaves one series out, of 400 tables (`experiments/future_few_series.py`, measured after a review found this, without a limit):

| Series | Usual weights | Balanced class weights | Balanced, 100 shuffles |
|---|---|---|---|
| 2 | 32 | **80** | **159** |
| 3 | 13 | **58** | **136** |
| 4 | 1 | **38** | **90** |
| 6 | 2 | 27 | **47** |
| 8 | 0 | 28 | 35 |
| 10 | 0 | 28 | 37 |
| 20 | 0 | 26 | 16 |

More shuffles make it worse, so this is not chance. An accusation with 2 to 10 series says that this can be the cause.

**What it does not see.** With several series, a leak through the average, spread or range of a whole series can stay unseen. Without fixed random numbers and with few series, so can a leak
through the later average of a series. Features that were built from later outcomes before the function is called are never checked.

**What earlier versions got wrong.** Each version was tested on new tables. Versions 1 to 4 were never committed, so their files are a record and cannot be reproduced.

1. The first only followed the predictions, and found as few as 30 of 400 forecasts with shuffled folds on the real series (`future_labels.txt`).
2. The second also changed later outcomes and met both limits it had. But up to 81 of 400 sound forecasts without fixed random numbers were accused (`future_changes_second.txt`), because a
   decision tree can give the same answer twice by luck and then another one. Since then a change must come back every time.
3. The third met three limits (`future_changes_third.txt`), but accused a sound rule that predicts the opposite of the average so far in 399 or 400 of 400 series (`future_reversal_third.txt`). After
   many high outcomes, a shuffled series has fewer high ones left. Now 14 to 29 of 400 are accused, for two such rules (`experiments/future_reversal.py`).
4. The fourth met the same limits (`future_changes_fourth.txt`), but compared with the later outcomes of the same series only. That hid leaks through the average of a whole series.

After the fifth was measured, it learned to draw the later outcomes of a single series anew, which shows outcomes that were scaled by the average and spread of the whole series. We ran the
first table above again with that change (`future_changes_rerun.txt`). With fixed random numbers every count of accused forecasts stayed the same. Without them the trees differ on every run, and
the worst group had 7.5% instead of 8.2%, which would have met that limit. The first run is the one that counts.

- **Do not read an excess in `audit` with `order` as a leak.** Sound forecasts on slowly changing series had one in up to 375 of 400 tables. That is why it says "cannot tell" unless you pass a
  forecast you trust.

**A leak that only `audit` with `order` sees.** The outcome covers the next 10 steps, and the forecast is refitted at every step. 100 tables per row, without signal
(`experiments/future_overlap.py`). `check_future` accuses no more forecasts with the leak than chance explains:

| Memory of the series | Gap before the test row | True excess | `check_future` | `audit` with `order` |
|---|---|---|---|---|
| 90% | 10 steps (sound) | -0.02 | 3 | 1 |
| 90% | none (leak) | +0.29 | 6 | 100 |
| 98% | 10 steps (sound) | -0.02 | 7 | 19 |
| 98% | none (leak) | +0.33 | 6 | 100 |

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

## One individual with two IDs

If someone has a second ID, for example after a second visit, keeping the IDs together does not keep the person together. Version 0.2.0 trusted the IDs and cleared such pipelines. Now `audit` also
compares the averages of the groups and answers "cannot tell" when some are far more alike than the rest. 200 simulated tables of 50 people without signal, with a pipeline that keeps
the given IDs together (`experiments/split_ids.py`):

| Share of each feature that belongs to the person | People with two IDs | True inflation | Cleared by 0.2.0 | Cleared now |
|---|---|---|---|---|
| 50% | 0 of 50 | 0.00 | 189 | 182 |
| 50% | 5 of 50 | +0.04 | 191 | **183** |
| 50% | 10 of 50 | +0.08 | 190 | 0 |
| 50% | 20 of 50 | +0.16 | 195 | 0 |
| 20% | 10 of 50 | +0.03 | 189 | **176** |
| 20% | 20 of 50 | +0.06 | 191 | **183** |

In the rows without a warning, 7 to 8 fewer are cleared than before, because scores below chance now clear nothing.

**It only notices a clear likeness.** If few people have two IDs, or people differ little, the pipeline is still cleared although it leaks. So a clean result says that it trusts your `groups`.

On the real datasets of the benchmark, the first column shows false warnings. Share of 50 tables with a warning (voice has one table):

| | Complete IDs | 10% of individuals with two IDs | 20% | 40% |
|---|---|---|---|---|
| Mouse proteins | 0% | 56% | 100% | 100% |
| Blood genes | 0% | 14% | 72% | 100% |
| Brain genes | 0% | 0% | 26% | 96% |
| Drug-treated cells | 0% | 4% | 34% | 92% |
| Voice | 0% | 0% | 0% | 100% |
| Blood chemistry | 0% | 0% | 0% | 64% |
| Heart recordings | 0% | 0% | 0% | 50% |
| Womb cells | 4% | 0% | 0% | 0% |

These are the numbers with the second look described below. It was added after we had seen the first version of this table, and it notices less: before, 80% of the mouse tables with 10%
split had a warning and not 56%, and 44% of the brain tables with 20% split and not 26% (`split_ids_first_look.txt`).

**People with very different numbers of rows.** An average of few rows is noisier, and that alone can make people look alike. An AI review found that this gave false warnings in most tables with many features. Since then
`audit` looks a second time, at the ranks of the averages, when some individuals have more than twice as many rows as others, and warns only if both looks agree. Tables with a warning, of 200 with 40 people, and in
brackets with the first look alone:

| Values | Rows per person | Complete IDs, 300 features | 1,000 features | 10 of 40 with two IDs, 300 features | 1,000 features |
|---|---|---|---|---|---|
| Normal | 1 to 7 | 0 (171) | 0 (200) | 0 (192) | 98 (200) |
|  | 1 to 20 | 0 (165) | 0 (200) | 63 (199) | 198 (200) |
|  | 1 to 100 | 0 (31) | 0 (181) | 200 (200) | 200 (200) |
|  | 20 to 200 | 0 (0) | 1 (4) | 200 (200) | 200 (200) |
| Sparse counts, about 0.4 on average | 1 to 7 | 4 (52) | **199** (200) | 0 (13) | 200 (200) |
|  | 1 to 20 | 0 (136) | 3 (200) | 0 (183) | 63 (200) |
|  | 1 to 100 | 0 (124) | 0 (200) | 105 (200) | 199 (200) |
|  | 20 to 200 | 0 (1) | 0 (146) | 200 (200) | 200 (200) |
| Very sparse counts, about 0.1 | 1 to 7 | 0 (0) | **14** (27) | 0 (0) | 3 (3) |
|  | 1 to 20 | 0 (0) | 0 (140) | 0 (0) | 3 (126) |
|  | 1 to 100 | 0 (0) | 0 (156) | 0 (65) | 22 (199) |
|  | 20 to 200 | 0 (0) | 0 (15) | 25 (82) | 173 (197) |

- **False warnings came in at most 4 of 200 tables, but for two cases.** With 1 to 7 rows per person and 1,000 sparse counts, 199 of 200 tables still got one, and 14 of 200 with very sparse ones. If you know that all
  are different individuals, pass `check_groups=False`.
- **The price is that fewer second IDs are noticed.** With 1 to 7 rows they mostly go unnoticed. The same holds for 1 to 20 rows, except for normal values with
  1,000 features, and for very sparse counts, except with 20 to 200 rows and 1,000 features. A clean result then says little about them. In the case with 199 false
  warnings, a warning says nothing either.
- With 100 features there was no false warning. Second IDs were noticed in at least 195 of 200 tables with normal values and 1 to 100 or 20 to 200 rows, in 133 with sparse counts and 20 to 200 rows, and in at
  most 3 otherwise.

This table was not planned and has no limit. The second look was chosen on other tables of these kinds, except the very sparse ones.

For the first two tables, both limits set in advance were met: warnings with complete IDs in at most 10% of the tables of each dataset, and in at least 80% of the simulated tables with 10 of 50 people under two IDs at a
share of 50%. It needs 20 to 5,000 individuals and at least 20 numeric columns, is not used with `order`, and `check_groups=False` turns it off. The result says when the IDs could not be compared.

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

## Earlier work and similar tools

**The idea is not new.** What this project adds is listed at the end.

- **Shuffling the outcome.** Ojala and Garriga [studied permutation tests for classifiers](https://www.jmlr.org/papers/v11/ojala10a.html) (2010). In chemistry, y-randomization
  [shuffles the outcome and repeats the whole model building](https://doi.org/10.1021/ci700157b), including the choice of features (Rücker and others, 2007). Görgen and others proposed to
  [run the same analysis on control data](https://arxiv.org/abs/1703.06670) to expose confounds and mistakes in the design (2018).
  Boulesteix and Strobl [used the error on shuffled labels](https://doi.org/10.1186/1471-2288-9-85) to measure how much picking the best of 124 classifiers flatters the result, not whether one
  pipeline leaks (2009).
- **Features selected before the split.** Ambroise and McLachlan [showed on two gene datasets](https://doi.org/10.1073/pnas.102102699) that this makes error rates look far too low (2002).
- **Repeated individuals.** Winkler and others describe [when to shuffle whole blocks and when to shuffle within blocks](https://doi.org/10.1016/j.neuroimage.2014.01.060) (2014). `groups` and `strata` follow
  the same two ideas. Chaibub Neto and others [moved labels between whole people](https://arxiv.org/abs/1712.03120) to measure how much a model recognises the person and not the disease
  (2017, [journal version](https://doi.org/10.1038/s41746-019-0178-x) 2019). Jamalabadi and others showed that
  [shuffling single trials gives too many false findings](https://doi.org/10.1371/journal.pcbi.1006486) when each person has several, and shuffle whole blocks (2018). [Saeb and others](https://doi.org/10.1093/gigascience/gix019) (2017) showed how much splitting single rows inflates clinical results. Alve
  [shuffles labels between participants and reruns the whole workflow](https://arxiv.org/abs/2608.26205) (2026). With eight candidate pipelines, keeping the chosen one
  fixed gave false alarms in 24% of simulations, and repeating the choice in 4%, from about 25 simulations each.
  Wadduwage and others [move labels between whole patients or isolates and train again](https://arxiv.org/abs/2601.06704), and take similar accuracy on true and moved labels as a sign of shortcuts or leakage (2026).
  Parashar and Bajaj [measure how far recognising the person could carry a score](https://arxiv.org/abs/2612.19212), before the model itself is trained (2026). In their EEG example with single rows split, accuracy
  is 83.1% on the true labels and still 77.3% on average with labels moved between people, so the average shows the problem, while p = 1/101, read alone, would let the score stand. Their method
  needs the IDs, and they name guessing them by clustering as future work.
- **Rows that are too alike.** Waldron and others look for [the same sample in several genomic datasets](https://doi.org/10.1093/jnci/djw146) (2016), and Wang, Choy and Goh for
  [look-alike samples that inflate test scores](https://doi.org/10.1016/j.isci.2022.104788) (2022). HAPPEN looks for [one person under several IDs](https://arxiv.org/abs/2610.09614) in collections of brain
  scans, and people review what it finds (2026). In genetics, [NGSCheckMate](https://doi.org/10.1093/nar/gkx193) (2017) and
  [Somalier](https://doi.org/10.1186/s13073-020-00761-2) (2020) compare DNA variants to see whether samples come from the same person. Handorf and others [cluster similar survey answers](https://doi.org/10.1371/journal.pone.0204394) to find people who enrolled more than once (2018).
  We compared `find_groups` with no published duplicate finder, such as [doppelgangR](https://bioconductor.org/packages/doppelgangR) by Waldron and others. The near-duplicate rule of
  [cleanlab](https://docs.cleanlab.ai/stable/cleanlab/datalab/guide/issue_type_description.html) would not be a fair comparison. It looks for rows much closer than the typical nearest neighbour, so it is not
  meant for tables in which most rows have a repeat.
- **Forecasts that see the future.** That nothing after a time may change an earlier output is [a known property](https://arxiv.org/abs/2607.04958) (Fonseca, 2026). The paper says that a test which
  reruns on a changed future proves nothing when it stays silent. That holds for `check_future` too. [peekproof](https://github.com/Thesimpleex/peekproof) cuts off or scrambles the data after a
  time, and does not judge functions that are not deterministic.
- **Leakage in published work and code.** Kapoor and Narayanan [list 294 affected papers in 17 fields](https://doi.org/10.1016/j.patter.2023.100804) (2023). Yang and others
  [find it in notebooks by reading the code](https://arxiv.org/abs/2209.03345), without running it (2022).

Tools that do something similar, as of December 2026:

- [`permutation_test_score`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html) of scikit-learn is the standard tool. It implements a test of Ojala and Garriga, and its p-value
  asks whether the real score beats the shuffled ones, not whether those are above chance. **Its `groups` mean the opposite of ours:** outcomes move only within a group, and here whole groups move.
  We ran both (scikit-learn 1.9.0) on 100 tables without signal, with 40 people and 4 rows each (`experiments/permutation_test_score.py`):

  | Leak | Tool | Real AUC | Shuffled AUC | p <= 0.05 | Called inflated |
  |---|---|---|---|---|---|
  | Single rows split | scikit-learn | 0.72 | 0.50 | 91 | |
  | | scikit-learn, `groups=person` | 0.72 | 0.72 | 0 | |
  | | `audit`, `groups=person` | 0.72 | 0.72 | 3 | 100 |
  | Features chosen before the split | scikit-learn, given the chosen ones | 0.88 | 0.50 | 100 | |
  | | scikit-learn, the same with `groups=person` | 0.88 | 0.88 | 0 | |
  | | `audit`, given the choosing as well | 0.88 | 0.88 | 2 | 100 |

  Without groups, it takes both leaks for signal. With them no outcome can move, because each person has only one, so p is always 1. Its documentation for 1.10.0 says that it
  warns about this. Version 1.9.0, which we ran, does not. It takes a model, so it cannot see steps before that unless they are part of it.
- [bioLeak](https://github.com/selcukorkmaz/bioLeak) (R, [paper](https://arxiv.org/abs/2604.10965)) moves labels between whole patients too, and has checks that deadsalmon lacks. [We compared the two](#compared-with-bioleak-041-r).
- [shamrun](https://github.com/sharing-123/shamrun) reruns any program that reads a data file, in any language, and counts how often it still claims a finding. It has nulls for patients,
  blocks and time series, and it can stop at a budget. It warns when shuffling single rows looks wrong for repeated measurements or a time series, and suggests another null.
- [placebokit](https://github.com/prashant7799/placebokit) checks a model you pass as a `fit` function against several kinds of placebo. Its README says that it cannot see steps fitted
  outside that function. Its `check_causal` changes all numbers after a cut and looks whether earlier features move. The first step of `check_future` takes that idea from it, for labels.
- [freqtrade](https://github.com/freqtrade/freqtrade/blob/develop/docs/lookahead-analysis.md), for trading strategies, has `lookahead-analysis`. It compares a full backtest with backtests on slices of the data.
- [leakproof](https://github.com/wshuv-o/leakproof) checks a split for shared subjects, near-duplicate rows and overlap in time, estimates the inflation against a safe split, and comes with a skill for coding agents.
- [Leakly](https://github.com/DeMONLab-BioFINDER/Leakly) reruns a whole pipeline on shuffled labels. Its page does not mention groups.
- [trustcv](https://pypi.org/project/trustcv/) checks folds for shared groups and tables for equal rows, and warns when rows look clustered. On request it looks whether shuffled labels score above chance inside
  the cross-validation. Its page says that features chosen before stay unseen there.
- [VeriPattern](https://pypi.org/project/veripattern/), first released in December 2026, lists label shuffles by cluster and in time, and a check for "inferred ID overlap". Its page does not explain how IDs are inferred.
- [cleanlab](https://docs.cleanlab.ai/stable/cleanlab/datalab/guide/issue_type_description.html) lists sets of near-duplicate rows and tests whether the order of the rows matters. The page we read does not mention shuffling labels.
- [DataSAIL](https://github.com/kalininalab/DataSAIL) ([paper](https://doi.org/10.1038/s41467-025-58606-8), 2025, of which we read the abstract) splits data so that similar items stay on one side. Its page does not mention checking a finished pipeline.

We ran only bioLeak and `permutation_test_score`, and read only the pages of the others. What this project adds, as far as those pages show:

- **The guess inside the audit.** None of them says that it guesses individuals from the similarity of rows and moves labels by that guess.
- **A warning when two given IDs look like one individual,** for any table of numbers. The idea is known for brain scans, DNA and survey answers.
- **The second step of `check_future`:** do predictions follow the outcomes that come next? It is experimental.
- **Convenience, not a new idea:** whole scripts are rerun in a sandbox, with the steps outside the model.

It is not an addition to bioLeak because that is written in R and reruns only its own fitting function. The [benchmark page](BENCHMARK.md#closest-work) names related studies of AI agents and
says how we searched. A [search made after the work](../results/literature_check.txt) is saved.

## Which version produced what

| Section | Version | Saved in `results/` |
|---|---|---|
| Known leaks | 0.0.1 | `kill_test.json` |
| More shuffles, harder cases | 0.2.0 | `many_shuffles_0.2.0.txt`, `harder_cases_0.2.0.txt` |
| Few individuals | 0.3.0 | `few_individuals.txt` |
| The ready-made baseline | 0.3.0 | `trusted_baseline.txt`, `few_individuals_baseline.txt` |
| Forecasts that use later outcomes | 0.3.0 | `future_overlap.txt`, `future_changes.txt`, `future_changes_rerun.txt`, `future_series.txt`, `future_few_series.txt`, `future_reversal.txt`; earlier versions of the check, which all call themselves 0.3.0: `future_labels.txt`, `future_changes_second.txt`, `future_changes_third.txt`, `future_reversal_third.txt`, `future_changes_fourth.txt` |
| Sites, several series and changing outcomes | 0.3.0 | `follow_the_advice.txt` |
| Very skewed features, sorted tables, `permutation_test_score` | 0.3.0 | `skewed_folds.txt`, `sorted_tables.txt`, `permutation_test_score.txt` |
| One individual with two IDs | 0.3.0 | `split_ids.txt`, and `split_ids_first_look.txt` before the second look |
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
to the saved one. What changed since are the verdicts in words, `min_inflation`, and that an audit without `chance` clears and accuses nothing. **0.3.0 gives the same groups as 0.2.0**
on all 66 tables, whole and with one row per individual, and the same scores in all 40 audits (`compare_versions_0.3.0.txt`). It moves the labels as 0.0.1 did on all
106 tables of the benchmark (`same_shuffles_0.3.0.txt`).
