# How well does deadsalmon work?

[Back to the library](../README.md)

Every number here comes from a script in `experiments/` and is saved in `results/`. The sections on real data and on guessing the groups
used version 0.0.1. Version 0.1.0 gives the same guess on every one of these tables except the womb cells.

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
| One fixed split | 6% | 10% | 18% | 28% |
| Changing splits | 5% | 5% | 5% | 5% |
| Either, with `min_inflation=0.02` | 1% or less | 0% | 0% | 0% |

**Harder cases, all without a leak** (`experiments/harder_cases.py`, 400 simulated tables per row, 20 shuffles, saved in
`results/harder_cases.txt`). Small tables and real signal make little difference. Slow changes over time do, because rotated labels that
drift are not independent of each other:

| Sound pipeline | Flagged, should be about 5% | With `min_inflation=0.02` |
|---|---|---|
| 10 people per class, one fixed split | 5% | 1% |
| The same, changing splits | 4% | 2% |
| 20 people per class with real signal, one fixed split | 7% | 1% |
| The same, changing splits | 5% | 1% |
| Forecast with `order`, no memory | 6% | 0% |
| Forecast, slow changes (each step keeps 95% of the last) | 11% | 4% |
| Forecast, slower changes (98%; 392 tables) | 17% | 10% |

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
| Womb cells | 0% | +0.30, +0.31 | +0.25, +0.25 | +0.01, +0.01 | -0.02, +0.03 |

So the guess is a good way to find a leak and only a partial way to fix one. To fix it, get the real IDs.

Repeats were detected in all 19 tables below, and in none of the same tables cut to one sample per individual. There
are more tables without repeats at the end of this section.

| Data | Tables | True pairs joined | Joined pairs that are true |
|---|---|---|---|
| Simulated | 6 | 100% | 71-94% |
| Voice | 3 | 56% | 60% |
| Mouse proteins | 5 | 64-81% | 93-97% |
| Blood genes | 5 | 93-94% | 85-90% |

The first version missed the mouse data completely and was fixed after that, so only voice and blood are untouched
tests. It needs at least 20 rows and 20 features, checks at most 5,000 rows, and cannot tell repeats from rows that share a batch, a tissue
or a cell type.
If the outcome differs between rows that look like repeats, those rows can only be shuffled one by one. `audit` then says
how many.

**Simpler ways do worse on the real data.** Average F1 for joining the right pairs (`experiments/compare_groups.py`). The last
two rows pick their setting for each table with the true answer, which nobody could do in practice:

| | Simulated | Voice | Mouse | Blood | False alarms on 19 tables without repeats |
|---|---|---|---|---|---|
| `find_groups` | 0.92 | **0.58** | **0.83** | **0.91** | 0 |
| Join rows with correlation above 0.5 | 0.00 | 0.01 | 0.03 | 0.06 | 13 |
| Above 0.7 | 0.00 | 0.11 | 0.04 | 0.06 | 7 |
| Above 0.9 | 0.00 | 0.01 | 0.62 | 0.00 | 0 |
| Best limit for each table | **1.00** | 0.20 | 0.72 | 0.29 | not tested |
| Average-linkage clustering, best cut for each table | **1.00** | 0.38 | 0.65 | 0.49 | not tested |

**On 94 saved agent scripts from the [benchmark](BENCHMARK.md), guessed groups exposed 34 of the 36 leaky ones and flagged none of the
58 sound ones** (`experiments/blind_audit.py`). The two it missed were the mildest (+0.05 and +0.07 with the true IDs).
On voice and mouse data the guess also understated most leaks, for example +0.18 instead of +0.24.

On the 50 scripts of stage 7 that had no ID, they exposed 25 of the 30 leaky ones and flagged none of the 20 sound ones. This check was not
planned. They caught all 17 leaky scripts that split single rows, but only 8 of the 13 that had tried to group them. Four of the five misses
are on womb cells, with up to +0.28 (`experiments/blind_audit.py stage7`). Both counts ignore inflation below 0.05, as the command line does.
By default `audit` has no such limit, and also flags some of the sound scripts. `min_inflation` sets one.

**With version 0.1.0 the count is 23 of 30, and 57 of 66 over both sets.** It guesses other groups on the womb cells only, and there it exposed
4 of the 10 leaky scripts instead of 6 (`experiments/blind_audit.py stage7 womb`). The counts above are those of 0.0.1.

**False alarms, and a few individuals with many rows each** (`experiments/false_alarms.py`, 200 new simulated tables per row and 500 features).
Version 0.0.1 missed tables with few individuals and took unrelated rows of rare 0/1 values for repeats. 0.1.0 fixes both when there are
hundreds of columns, at a price:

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

## Compared with bioLeak 0.4.1 (R)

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
- **That row is not like for like:** bioLeak was given the 20 features already selected, and deadsalmon all 2,000 with the
  selection step. It shows what happens when a step is left out. In the "Clean" row both tools do the selection
  inside the folds, and both are right.
- bioLeak also has target-proxy scans and guarded preprocessing, which deadsalmon lacks. Its duplicate detection and
  time-series designs are broader than `find_groups` and `order`, which were added after this comparison and not
  compared.

Reproduce: `python experiments/compare_bioleak.py DATA`, then
`Rscript experiments/compare_bioleak.R DATA R_LIBRARY results/compare_bioleak.csv`.
