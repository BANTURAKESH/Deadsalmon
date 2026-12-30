# Changelog

## 0.7.0 (not released yet)

An outside critique was checked claim by claim. The same scores give the same verdict as in 0.6.0. One call that gave a wrong answer now stops with an error.

**Changed**
- `audit` refuses `trusted_cv(..., groups=person)` as `chance` if `audit` itself got no `groups` and `check_groups=False`. That said two different things about the rows, and [hid leaks in 90 of 100 tables](docs/VALIDATION.md#groups-that-only-the-baseline-knows). It
  still runs if few of those groups have several rows, if the outcome differs within any of them, with `order`, or if they are the individuals you passed as `strata`.
- `alpha` must be at least 0.000001 and at most 0.5 in `audit` and `replay_audit`. Beyond that the limits crossed each other or were infinite.

**The answer says more**
- The reminder that a feature can give the outcome away needed at least 19 shuffles and a clean verdict. It now comes with any number of shuffles, and with `cannot tell` if there is no clear excess, whenever the real
  outcomes score better than nearly all shuffled ones. With few shuffles it also says how often that is luck.
- A clean result with very few individuals says that it says little. Before, only a warning did. If their scores lie below chance, it no longer says that more shuffles settle that.
- It names the number of folds of a `trusted_cv`, whether they balance the classes, and whether it scores all folds together, because yours have to match.
- Rows that look like their neighbours can also be a time series, and it says so.
- A time series that is flagged against a forecast you trust comes with a note that slow changes cause false alarms, and that more shuffles do not settle them.
- A clean result with `order` says that it trusts that all rows are one series, if you gave no `groups`.
- The limits for a stricter `alpha` are no longer rounded: `alpha=0.005` gave a "100% limit", and now gives 99.5%.
- A score that is not a number can come from text in the table. The error now says that too.

**New**
- `--alpha` for `deadsalmon replay`, and `alpha` for `replay_audit`.
- `design["baseline"]` in the result and its JSON: the folds of a `trusted_cv` in `chance`.
- The guide has [a short function](docs/GUIDE.md#features-that-give-the-outcome-away) that lists the columns that separate the outcomes best on their own.

**Corrected advice**
- **A surprising excess in a slow time series:** the guide said to rerun it with 100 shuffles and let those decide. That [does not settle it](docs/VALIDATION.md#slow-series-and-more-shuffles): in slow series of 800 rows most false alarms survived, and
  100 shuffles from the start raised them from about 1 in 10 to 1 in 4.
- [In automated tests](docs/VALIDATION.md#in-automated-tests), `n_null=40, alpha=0.01` fails for about 1 in 50 sound analyses, instead of 1 in 10 with the defaults.
- The examples with a CSV file keep columns of True and False, and the guide and the notebook name the columns that they leave out, as the README did.
- The README says how many of the benchmark's runs used real data, and for how many the model could be checked. [What we know from real data](docs/VALIDATION.md#on-real-data) has its own section.

## 0.6.0 (never released)

The same scores give the same verdict as in 0.5.2, except in two cases, both under "Repaired": a `mapper` that returned scores out of order, and Arrow dates with pandas 2. If you used such a `mapper` with a function as `chance`, run the audit again.

**New**
- `to_dict()` and `--json` hold everything the verdict rests on, and [a page lists every key](docs/API.md#the-json-output). `design["versions"]` names the versions of deadsalmon, numpy, scipy, pandas and scikit-learn that ran the audit.
- [What a version number means](docs/API.md#what-a-version-number-means), and in the README how to install one fixed version.
- The guide shows how to run the shuffles with joblib, dask and job arrays.
- Most scores exactly 0, as F1 gives when a model never predicts the rare outcome: unless the verdict is `inflated`, the answer now says that a leak can stay hidden, and names scores that work.

**Repaired**
- A `mapper` can return the scores in any order. Before, a baseline was then compared with the score of another shuffle, without a word, and that could hide a leak.
- A result saved with `pickle` named the version that read it, not the one that made it.
- `roc_auc` with three or more classes: the error blamed missing values or text. It now also names this cause and the scores to use.
- Wrong types for `n_null`, `alpha`, `min_inflation`, `trusted_cv(seed=...)`, `scoring` and `assert_not_inflated` are named at once. So is a `mapper` that returns futures.
- With pandas 2, an Arrow date that differs in every row was taken for a name and not for a time, so rows that are equal but for that date were counted as sure copies. They are now only mentioned, as with other dates that pandas knows as such.
- The warning about exact copies says that failed samples, filled in column by column, look the same.
- README: the example can be combined with the rows of the table below it, and says what a regression needs. The notebook installs everything it uses.

**Measured**
- [People with uneven rows and `GroupKFold`](docs/VALIDATION.md#uneven-rows-and-groupkfold): the baseline we advise works with as many cases as controls. With a rare outcome, nearly every audit stops with an error, which the pages did not say. They and two of the error messages now name the way out.
- [p in short time series](docs/VALIDATION.md#p-values-along-time) is too small below about 60 rows, and `methods()` says so. The verdict does not use it.

**For contributors:** a GitHub job with real AnnData, PyTorch, RDKit, zarr and Arrow objects, tests for five bugs that a reviewer had planted unnoticed, and six experiments that now save under a name with the version, so that they no longer replace the results of older ones.

## 0.5.2 (never released)

The same audit by AI found mistakes in the input that passed without a word. Labels move exactly as before for the same seed, and scores are unchanged.

**Now refused**
- **Rows in another order.** If two pandas or AnnData inputs name the same rows in different orders, outcomes would belong to other rows. `audit`, `trusted_cv`, `shuffle_labels` and `check_future` now stop and say how to sort them. A leaky analysis could be cleared if only `strata` was in another order.
  **This also stops you if a table was numbered anew after sorting**, as by `reset_index`, and another input still has the old numbers. Then the order is right: pass that input with `.to_numpy()`.
- **Missing outcomes in a list or array of text.** They became a class called "nan". The text "nan" now counts as missing, also in `groups`, `strata` and `order`.

**Copies of a row that went unnoticed** ([how often](docs/VALIDATION.md#one-individual-with-two-ids))
- **People entered twice under two IDs were missed if each had several similar rows**, and the leak was cleared in 96 of 100 tables. It is "cannot tell" now, if two or more different rows of a person are there twice. A single one is only mentioned.
- **So were copies that differ only after about seven digits**, as after most PCAs or if one entry was stored in single precision ([exceptions](docs/VALIDATION.md#one-individual-with-two-ids)).
- **A clean answer now says how many rows equal another one if that may be chance**, or if they only differ in a time or whole number that can belong to the entry (`AuditResult.unsure_copies`). It also says so if `check_groups=False` with `groups` turned the search off.

**Instructions**
- The front page and the printed answer say that `KFold` and `GroupKFold` need `balanced=False`, also for scores averaged over the folds.
- The guide's example of a parallel run now gives the same result every time.

## 0.5.1 (never released)

An audit by AI, made as an outside lab would before relying on this library, found two serious mistakes. Labels move exactly as before for the same seed, and scores are unchanged.

**Repaired**
- **R², F1 and average precision got wrong verdicts if one person was left out at a time.** `trusted_cv` averaged them over folds that hold only one outcome, where they say little. Of 100 sound analyses, 98 with R², 100 with F1 and 9 with average precision were then called inflated, and
  1 of 100 leaks in R² was cleared. It now stops before your analysis runs and asks for `pooled=True`, which gave the right answer in all 600 audits of [our simulations](docs/VALIDATION.md#other-scores-for-all-folds-together).
  **This also stops you if your own analysis averages these scores over such folds**, which used to work: it is refused if more than half of the folds hold one outcome, on average over the shuffles. Score all predictions together in both, or use accuracy or the mean absolute error.
- **The front page named `pooled=True` for ROC AUC only.** Every score of all predictions together needs it: without it, 85 of 100 sound analyses with R² were called inflated. The page, the guide and the printed answers now say so.
- **An audit could overwrite your own outcomes in an AnnData object that stays on the disk** (`read_h5ad(..., backed="r")`), if your function writes into `X.obs`, as the guide advises. The same happened to a part of such an object, as in `cells[good]`. Your function now gets its own copy of everything but the tables in the file, and its own
  handle on that file, so writing the object to another file no longer moves yours there.

**New warnings**
- If something in `X` cannot be copied, such as an open file, a warning names it, and everything around it is copied. Before, all of `X` was shared without a word.
- If an AnnData object or a zarr table is open for writing, a warning says that your function can change the file.
- If the baseline averages R² over small folds and lies below -10 and your analysis does not, the answer names that first, and not a leak.

## 0.5.0 (never released)

A deep review by AI looked for wrong verdicts, and this version repairs those that it found. Labels move exactly as before for the same seed, and scores are unchanged.

**Wrong verdicts, repaired**
- **People entered twice were cleared if every row was said to be another person.** `check_groups=False`, which the front page tells you to pass for one row per person, also turned off the search for exact copies. They now give a
  warning and "cannot tell" ([how often, and in which tables they go unnoticed](docs/VALIDATION.md#one-individual-with-two-ids)). If equal rows really are different people, pass `groups=np.arange(len(y))` as well.
- **A score that never changes passed automated tests if its distance from chance was below `min_inflation`**. A script that never reads its table gives such a score. The command line has a margin of 0.05 for `auc`, so `--strict` let it pass. It is "cannot tell" now.
- **Sound analyses were called inflated if people have very different numbers of rows and one outcome is rare.** An AUC over rows can then be above 0.5 without a leak, if a feature follows the number of rows. An excess against `chance=0.5` that is not
  clearly larger than this explains is now "cannot tell", and the answer asks for `trusted_cv` as `chance`. The price is that leaks up to that size get this answer too, about 0.18 AUC with 1 to 100 rows per person and 10% cases, and 0.05 with 2 to 8 rows ([how often](docs/VALIDATION.md#people-with-very-different-numbers-of-rows)). `AuditResult.uneven_rows` has the size, worked out for five folds that balance the classes. With more folds, or with `GroupKFold`, an AUC can rise further and still be called inflated. The answer then names this as a possible cause.
- **A total leak whose score is 1 only up to rounding was "cannot tell"** if that score never changes. It is "inflated", as with exactly 1.
- **The example with your own table audited this library's own cross-validation**, so whoever changed only the names got a clean answer that said nothing about their analysis. It is an ordinary analysis now, on the front page and in the demo, with a comment that yours goes there.

**Better answers**
- **Exact copies are equal in every column, IDs aside.** Text and rarely filled columns count too, so rows that differ only there are no longer called copies. Your `groups` or `strata`, row numbers, and text that no two individuals share are left out, unless that text is mostly numbers, because a person who was entered twice has two of them. Failed samples stored as zeros are no copies, also with sex or site beside them. Two columns for one yes/no question count once. Copies are looked for in tables of up to 10 million cells and not only 5,000 rows, and a clean result says when they could not be looked for (`design["copies_compared"]`).
- An answer that is "cannot tell" names no limit for an excess below `min_inflation`, as `to_dict()` already did not.
- The texts on `chance` say that balanced accuracy is 0.5 only if every fold has both classes.
- The guide warns that threads which fit one shared model can make a leak look smaller, and shows how to avoid it.
- The page on validation says why p is somewhat too small along time. p itself has not changed.

## 0.4.0 (never released)

Six AI reviewers visited the public repository as strangers, and three others tried to disprove what they found. Eight more reviewed the repairs
and planted bugs in a copy, to see which ones the tests miss. This version repairs the wrong verdicts among their findings. Labels move exactly as before for the same seed, and benchmark scores are unchanged.

**Wrong verdicts, repaired**
- **A leak could hide behind an AUC of all predictions together**, as when one patient at a time is left out. Without signal, such an AUC lies below 0.5, so `chance=0.5` cleared leaky
  analyses ([how often](docs/VALIDATION.md#one-auc-for-all-folds-together)). `trusted_cv(..., pooled=True, folds=N)` is the baseline for it, and every clean result against 0.5 says so.
- **The advice on forecasts got sound ones accused.** The baseline needs the same gap before the test period as your forecast, not just any gap.
- **`deadsalmon replay --with` takes no table with the real outcomes.** A script that read the data by its fixed name got them on every shuffle, and was called inflated. It is recognised per row and per individual, however the outcomes are written, if the column has the same name. Other copies are not.
- **`find_groups` made some of the likeness that it found.** Taking out what all rows share makes unrelated rows a little alike if some are noisier than others. An estimate of that part is now subtracted
  ([what changed](docs/VALIDATION.md#rows-that-differ-in-noise)). Guessed groups can differ from those of 0.3.0. The check for one individual under two IDs gives fewer false warnings and
  notices more of them, except in sparse counts with few rows per person. Its second look at uneven groups is gone ([how often](docs/VALIDATION.md#one-individual-with-two-ids)).
- **`trusted_cv` spreads the outcomes evenly also when they change within a person.** It looked at the first row of each person only, and could end with a fold of one class.
- **`check_future` misses fewer leaks that start late**, because one of its cuts is now as late as possible.
- **Exact copies of a row under another ID** give a warning and "cannot tell". Before, a record entered twice was not mentioned if you passed `groups`, and `find_groups` missed copies in rounded values.
- **An excess below `min_inflation` clears nothing if repeats may be hidden**: without `groups`, with guessed or look-alike ones, or with exact copies. It gave "slightly above chance", which passes automated tests.
- **Leaving one person out can be cleared with sites as `strata`**, if you pass the people as `groups`.

**New**
- `deadsalmon.testing.assert_not_inflated(result)` for automated tests, and `deadsalmon replay --strict`. Both also fail on "cannot tell".
- `audit(..., checkpoint=FILE)` and `--checkpoint FILE` keep every finished score, so that a long run goes on after a stop. A file from other data, groups, scripts or another seed is refused.
- `trusted_cv(..., balanced=False)` makes folds that do not balance the classes, for analyses with `KFold` or `GroupKFold`.
- `trusted_cv(..., features=...)` takes the table out of an AnnData object or a dict, for models that do not do it themselves.
- `find_groups(X).copies` counts rows that are exact copies of another one, and `audit` warns about them. `AuditResult.shared_copies` counts those in different groups.
- The front page has two moving pictures: what an audit does, and how often AI agents' scripts were inflated. `experiments/readme_figures.py` draws both from the example and the saved runs.
  They stand still for readers whose computer asks for less motion.

**Code that ran with 0.3.0 can behave differently**
- `if audit(...)` and `assert audit(...)` raise an error. They were always true, also for a leak.
- `inflation_at_most` is `None` when repeats may have been missed or the verdict is "cannot tell". The limit does not cover what those can hide.
- The baseline runs once before the first shuffle of the pipeline, so that a mistake in it shows at once. A `map` with a fixed number of tasks gets 1, then the rest. Its items are now pairs of a number and labels: pass them on as they are.

**Better answers**
- An inflated result starts with the two commonest leaks. If the groups were guessed, it says that a batch can look like an individual.
- Folds that never change are named as a cause only for those that follow from the outcomes, or for a baseline.
- A clean result gives the limit for the average inflation on this table, no longer as what "cannot be ruled out".
- One individual under two IDs is often missed. The result says so now, and in which tables.
- **With uneven numbers of rows per person, a flag names the folds as a possible cause.** scikit-learn's group folds then hardly change, even with `shuffle=True`, and called 25 to 35 of 200 sound analyses inflated
  ([how often](docs/VALIDATION.md#few-or-uneven-individuals-with-the-ready-made-baseline)).
- If neighbouring rows look alike, a clean result asks about several rows of one person, not only about sites.
- An error names the shuffle and whether the pipeline or the baseline failed.
- With `order`, a result that uses p to argue for signal says that p is somewhat too small if the outcome changes slowly ([how much](docs/VALIDATION.md#p-values-along-time)).

The README has a new opening, an example with your own CSV file, and a fairer answer to how much the library helped the AI agents. A release now runs all tests first.

## 0.3.0 (never released)

AI reviewers scored every part of the project against published standards, and this version closes many of the gaps they found. Labels still move exactly as
before for the same seed, and benchmark scores are unchanged.

**New**
- `trusted_cv(model, scoring=..., groups=...)` makes the trusted cross-validation that scores other than AUC need. Before, everyone had to write it.
- `check_future(forecast, X, y, order=...)`, **experimental**, shows whether a forecast uses labels of later rows. It can only find a leak, never clear a forecast.
  With fixed random numbers it found every leak in our two large simulations, and accused about 5% of sound forecasts. In the worst groups of tables that was 8% to 9.5%, and two of five limits set in
  advance failed by a little. With 10 series or fewer it is wrong more often, if a forecast holds out whole series. It is the fifth version, and each earlier one had a fault that showed only later ([details](docs/VALIDATION.md#forecasts-that-use-later-outcomes)).
  It changes only later labels and sees whether earlier predictions move, an idea from placebokit's `check_causal`.
  It refuses text with three or more classes, because it cannot know their order.
- The command line takes errors with `--lower-is-better`, and files that a script imports with `--with FILE`. Ctrl-C, a closed terminal, or being ended by `timeout` or a job queue, stops the script and
  what it started.
- `AuditResult` has `to_dict()` for saving, `methods()` for the sentences in a paper, `plot()`, `above_chance` and `design`.
- **`audit` warns when some of your `groups` look alike**, as if one individual had two IDs, and then does not clear the pipeline. It only notices a clear
  likeness, and counts that are mostly zero, with few rows per person, can get a false warning ([how often](docs/VALIDATION.md#one-individual-with-two-ids)). `AuditResult.alike_groups` has the share. On the command line, `--no-repeats` with `--groups` turns it off.
- Scores in small units, such as squared errors of returns, are shown with three digits. Before, they printed as 0.000.
- The command line takes any score with `--score KEY`, compared with `--chance NUMBER` or with a second script, `--baseline SCRIPT`. The margin is 0.05 for the
  default `auc` and 0 for any other `--score`. In Python, `replay_audit(score=...)` needs `chance` or `baseline`. The JSON names the
  version, every setting and the checksums of the script, the baseline and the data.
- **AnnData objects and PyTorch tensors, also on a graphics card, are taken as they are, and the library's own checks now look inside them.** Before, one individual under two IDs went
  unnoticed in them, although a plain array with the same numbers got a warning. A part of an AnnData object, passed whole, also reached the pipeline with all its rows. The guide has [an example for each format](docs/GUIDE.md#data-as-you-have-it).
  Hidden values of a masked array count as missing. The checks no longer read datasets that load their rows when asked, such as image files.
- The README opens with a picture of the first example, and with a [demo](docs/demo.ipynb) that runs in the browser.

**Code that ran with 0.2.0 can behave differently**
- **With `strata` and a number as `chance`, a clean result is now "cannot tell".** Shuffling within sites can push sound scores below chance, which hid large leaks. Pass a baseline as `chance`.
- A score that is not a number stops the audit at once, not after all runs.
- **A score that never changes clears nothing.** Such a pipeline may ignore the labels it is given, or always name the commoner class. Before, that gave "no inflation found".
- **When nobody gives `chance`, `audit` always answers "cannot tell".** 0.5 was assumed before, and sound pipelines scored on accuracy, F1 or average precision were
  called "inflated". If the score is an AUC, pass `chance=0.5`.
- An excess is "cannot tell" if the labels can be handed out in fewer than 20 ways, as with 5 individuals and two classes. Against a baseline function, 20 ways are too few as well, as with 6.
- **Scores that stay below chance are now "cannot tell", also when the gap is small.** If even the upper bound is below chance, a leak of about that size could hide. About 1 in
  20 sound pipelines get this by luck with a fixed `chance`, and more shuffles settle it.
- `audit` refuses a pipeline that returns errors above 0 beside a scikit-learn baseline that makes them negative.
- `flagged` is gone from the JSON of the command line. It is `above_chance` now, because it never meant the verdict.
- Text times from several time zones are refused, because they do not sort by time.
- `X` and `y` with different numbers of rows are refused.
- With `groups` that look alike, a clean result is now "cannot tell". Pass `check_groups=False` if all of them are different individuals.

**Better answers**
- The advice on a baseline says that it has to split as your analysis does. Holding out whole sites or series when the analysis does not gets sound ones accused
  ([guide](docs/GUIDE.md#several-sites-or-batches)).
- An inflated result asks whether a number passed as `chance` is right, since 0.5 is wrong for accuracy with unequal classes.
- A clean result says what `check_groups=False` rests on, and that a number for `chance` which is too high hides a leak.
- A step that used the outcome before the audit is named beside a feature that gives it away.
- A clean result says that it trusts the `groups` it was given, and names batches as a possible cause when the real labels score better.
- Common mistakes, such as passing a model, a column name or a pipeline that returns nothing, get a message that says what to do.
- **`audit` notices when neighbouring rows look alike**, as in a table sorted by site. Folds that take the rows as they stand, such as `cv=5`, can hide a leak there or fake one
  ([how often](docs/VALIDATION.md#sorted-tables)). An inflated result always names such folds as another possible cause.
- An analysis that leaves out one person or site at a time can be cleared against a `trusted_cv` with as many folds as groups. The two have the same folds, so equal scores are no accident.
- If the commonest outcome alone would score more than the `chance` you passed, the result says so first, because the score may be accuracy.
- "Slightly above chance" says how large the inflation may be, and that real signal can cause it too.
- `groups="inferred"` works when `y` has several columns. Before, it stopped with an unclear error.
- The command line hints at `--lower-is-better` whatever the verdict, and knows the names of more errors.
- Swapped `X` and `y`, a column name as `groups`, missing `y` and lists of tables get messages that say what to do.
- An inflated result with fewer than 20 individuals says that folds which never change can cause it, and what to do.
- A result says when your IDs could not be compared with each other, that a baseline is trusted, and that a feature which gives the outcome away is not seen.
- Tables with columns that are not pandas tables, such as pyarrow's, no longer stop `audit`.
- Large scores, such as squared errors in dollars, are compared with a limit that grows with them. Before, a copy of the pipeline as its own baseline could clear a leak.
- The package has type hints that type checkers can read.
- The check for repeats is faster on large tables, with the same groups on every table that we compared.

**Benchmark: a correction**
- **14 runs were not answered by the model they are labelled with.** On the drug-treated cells, a safety filter of the requested Claude model took the
  task for biology research, and Claude Code went on with an older model. This was not noticed when the results were written. No conclusion changes
  without these runs. [The benchmark page](docs/BENCHMARK.md) has the details.
- New: intervals that resample whole datasets, results at other limits, one table of all runs (`results/runs.csv`), and a [datasheet](docs/DATASHEET.md).
- New: the 120 scripts of stage 8 without signal, run again on other shuffles. 11 instead of 13 of the scripts written with the library are inflated, and the other
  counts stay the same ([details](docs/BENCHMARK.md#how-sure-are-the-main-numbers)). The planned verdicts are unchanged.
- **Task set 1.1:** 25 tasks instead of 16, with lab plates, time series and real signal, a `summary` that compares agents, baselines, and fresh tables with
  `--seed-offset`. Tasks 1 to 16 are unchanged. The page now says that the blood data state no licence.
- **Corrected:** why the blood scripts scored lower on the planned shuffles than on new ones. Most likely those shuffles scored low by luck.
- Stage 8 compared with the written warning too, on both sets of shuffles, and an account of how the guess of repeats was used.
- The closest earlier work was searched again, and `results/literature_check.txt` keeps what was searched and found.
- **Task set:** scripts are run even if the report cannot be used, `summary` has a column for runs without a result or report, and scores close to the limit are named.
- **Task set:** `summary` also counts reports whose AUC is not the one the script gives, and `scores.json` has the standard error of the shuffled average (`null_se`).
  No result changes. `experiments/Dockerfile` and a GitHub job for it are new.
- The benchmark page shows the main result as a figure, names the closest related study, and says where each table comes from.
- `docs/SECOND_READER.md` has everything a second person needs to check how the agents' scripts were classified. Nobody has done so yet.

## 0.2.0 (never released)

Two rounds of AI review found answers that were confidently wrong. Labels still move exactly as before for the same seed, so benchmark
scores are unchanged (`experiments/same_shuffles.py`).

**Code that ran with 0.1.0 can behave differently**
- **"No inflation found" now needs `groups`, or `check_groups=False`.** Without either, a clean audit says "cannot tell", even when no
  repeats were noticed, because weak ones go unnoticed and still hide a leak. The same holds with `strata` or `order` alone.
- `chance` has a default only when the outcome has exactly two values. Before, 0.5 was also used for five classes, where a leak could
  look like no inflation.
- `min_inflation` is the smallest *average* excess that counts, in Python and on the command line. Before, the two used different rules.
- `AuditResult.in_doubt()` became `reasons()`, a list of sentences.

**Flags that are no longer called a leak**
- **With `order`, an excess over a fixed chance level is now "cannot tell".** Daily cycles, and individuals who differ in how often they have the
  outcome, gave "inflated" for sound pipelines. A forecast you trust as `chance` separates the two. On the command line, `--order` therefore never says INFLATED.
- The same goes for `strata` that differ in how often they have the outcome, and for guessed groups that are really the two classes.
- A pipeline whose score never changes gives "cannot tell". When real labels score no better than shuffled ones, the result asks whether the pipeline
  uses the labels it is given.
- Rounding errors no longer count as an excess.

**Leaks that are no longer missed in silence**
- Scores clearly below chance now give "cannot tell". That also catches errors that were not made negative.
- **For scores other than AUC, `chance` should be a cross-validation you trust.** The dummy model that the documentation recommended flags sound
  pipelines for F1 and average precision, and hides leaks in R² and, with unequal classes, in accuracy. It must have the same number of folds.
- Beating the baseline in nearly every shuffle is no longer cleared because one wild baseline score blurs the average.
- A clean result with scores a little below chance says that they can hide a leak of that size, not that at most +0.000 is possible.
- `order` refuses text that does not sort by time, such as 31/01/2024. Before, only the command line did.
- A pipeline cannot be its own baseline, and scores identical to the baseline give "cannot tell".

**Other**
- Missing labels are counted and named, on the command line too. Before, the message was about groups.
- Outcomes that change within an individual, such as before and after treatment, get advice that works: `strata` with `check_groups=False`.
- A failed script shows its whole last error. IDs of mixed types, text tables and `y` with one column get clear messages.
- `replay_audit` takes `chance`, as `audit` does.
- When a script works on the outcomes as given but not on shuffled ones, the message says how folds can cause that.
- Minimum versions: numpy 1.24, scipy 1.10, and pandas 1.5 for `replay`.
- **A subset of an AnnData table, such as `cells[chosen].X` or `cells[:, genes].X`, stays a subset.** Before, the pipeline got the whole table when it
  was sparse, or the rows in their old order, mostly without any error. The same happened with `.obs` and `.layers`.
- `strata` and outcomes can be text with older numpy too, such as every version for Python 3.10.
- Messages about folds with one class say that shuffled `StratifiedGroupKFold` causes them before scikit-learn 1.8.
- The README has examples for regression and for single-cell data.
- The source archive has the documentation and the library's own tests.
- The JSON output has `reasons`. Its `flagged` still means clearly above chance, whatever the margin.

**Benchmark**
- Other people can run the eight tables on their own agent ([docs/TASKSET.md](docs/TASKSET.md)).
- `agent_pilot.py rescore` scores saved scripts again without starting an agent.
- The pages show "yes" answers beside inflated scores, results with and without the womb cells, and other cut-offs than 0.05.
- Stopping a batch now stops its agents, and an odd file left by an agent no longer loses its run.
- Error messages stay in cleaned transcripts.

## 0.1.0 (never released)

Benchmark scores are unchanged: labels move exactly as before on all 106 different tables of the agent benchmark
(`experiments/same_shuffles.py`).

**No more false reassurance**
- A clean audit on guessed groups, or on rows that look like repeats, now says "cannot tell" instead of "No inflation found".
- A clean audit says how much inflation it cannot rule out (`upper_bound`; `inflation_at_most` in JSON).
- `audit` says so when it could not look for repeats at all, for example in a table with fewer than 20 columns. If every row is a different
  individual, `check_groups=False` or `--no-repeats` settles it.
- "Slightly above chance" is a verdict of its own: a clear excess that `min_inflation` says to ignore.
- `result.verdict`, `print(result)` and `result.may_miss_repeats` are new.

**Finding repeats**
- A few individuals with many rows each are now found.
- Unrelated rows with hundreds of rare 0/1 columns are no longer taken for repeats. With a few dozen, that can still happen.
- **The price:** unrelated rows from a few tissues, cell types or batches now count as possible repeats. On the womb cells of the benchmark the
  guess exposes 4 of 10 leaky scripts instead of 6.
- Tables under 60 rows need more evidence.
- Sparse tables and nullable pandas columns are read. Tables over 5,000 rows give a warning instead of silence.

**Wrong answers that gave no error**
- A pipeline that edits its data in place no longer affects the next run: each call gets its own copy.
- `groups`, `strata` and `order` must have one value per row and no missing values.
- `alpha` must be between 0 and 1. `order` moves whole rows when `y` has several columns.
- `order` warns when the outcome is periodic or has only a few episodes.
- A mistyped script path gives exit code 2, not 1.
- The command line refuses empty IDs, unclear dates, columns without a name, and hiding the outcome, and says why.

**Other**
- Process pools work as `mapper`. Failed scores say how many shuffles failed.
- `deadsalmon --version`, type hints, and a check of the built package on every push.
- The benchmark and the validation have their own pages in `docs/`.

## 0.0.1

First version, called `nullaudit` until December 2026. The agent benchmark was scored with it (commit `575967e`).
