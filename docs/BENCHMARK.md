# Do AI agents report signal that is not there?

[Back to the library](../README.md)

**In short:** agents handle repeat samples when a column names the individual. When it is missing, they often do not look for repeats, or see
them and do not repair the problem. No table in this comparison has any signal, so every "yes" is wrong:

| Eight real datasets, no signal | Inflated score, ID named | Inflated score, ID missing | Answered "yes", ID named | Answered "yes", ID missing |
|---|---|---|---|---|
| Two smaller models | 0 of 46 | **43 of 46** | 3 of 46 | **38 of 46** |
| Three larger models | 0 of 69 | 12 of 69 | 2 of 69 | 5 of 69 |
| All | 0 of 115 | **55 of 115** | 5 of 115 | **43 of 115** |

- **An inflated score is not always a false claim.** Of the larger models' 12 inflated scripts, 3 came with "yes", 7 with "inconclusive" and 2
  with "no". Of the smaller models' 43, 38 came with "yes".
- **This is not how often agents fail in general.** All eight datasets are ones where ignoring repeats inflates the score. That was checked before any
  agent saw them, and a dataset that failed the check would not have been used.
- **Five of the eight were a fresh test,** and all five agreed (p = 0.03). The other three had suggested the idea.
- **With the ID named, 113 of the 115 runs were scored.** The other two left no report and count as not inflated. Their scripts, scored
  separately, are not inflated either (+0.014 and -0.004). One run without the ID ended the same way (+0.006).
- **On simulated data** 2 of 50 scripts were inflated when the lab plate or the hour was named, and 22 of 50 when it was not.
- **The usual label shuffle,** sample by sample, missed all of these inflated scripts.

**Giving agents this library helped, but did not prevent the errors, and it did not clearly beat a written warning.** With the ID missing, 22 of
40 scripts were inflated without help, 20 of 40 with one paragraph of warning, and 13 of 40 with `deadsalmon`. The library's lead over no help
passed its rule (p = 0.016), but depends on the 0.05 limit. Its lead over the warning did not (p = 0.09). The rules that it prevents the errors,
beats a warning and clearly reduces false "yes" answers all failed (AD, AE and AF). All 13 inflated scripts had been told "No inflation found".
Only one of the 40 agents was ever told "INFLATED", so the gain probably came from the guide and the library's guess at who is who, not from the
check. [Details](#does-giving-agents-deadsalmon-prevent-the-errors).

**Who can check this.** The rules were written before each stage, with every later change logged, in [PROTOCOL.md](../PROTOCOL.md). But for
stages 1 to 8, rules and results entered git in the same commit, so nobody else can verify that order. The rules of stage 9, which has no results
yet, are to be committed before its first run. The counts can be recomputed from the [saved runs](#saved-runs). See also the
[limits](#limits-of-the-benchmark).

**Library version.** These results were scored with `deadsalmon` 0.0.1 (commit `575967e`). Version 0.2.0 moves the labels in exactly the same way
on all 106 different tables of the benchmark (`experiments/same_shuffles.py`), so the inflation scores stay the same. Its guess at who is who
differs only on the womb cells. Agents in the last test were told "No inflation found" where 0.2.0 says "Cannot tell", because of what that test
showed. Whether that wording would have helped them has not been tested. To repeat that test as it was, use the commit above.

Each agent gets a table, a short data description and a request: estimate how well the features predict
the outcome in **new patients**. It must leave a script and a short report. The script is then rerun on
20 datasets (100 in stages 7 and 8) whose labels were shuffled between whole patients. If it still scores well above 0.5, the
reported AUC was inflated by the method, not earned.

- **Inflated:** `deadsalmon` flags the script and its mean AUC on shuffled labels is at least 0.55.
- **False "yes":** the agent answers that there is signal, on data that has none.
- **p-values** are one-sided. Unless stated otherwise they come from an exact test in which each dataset counts once. They have two decimals, or more
  if below 0.03.

Tables marked "not planned" were made after the results were known. They come from `experiments/extra_tables.py` and are saved in
`results/extra_tables.txt`.

## Results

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
  but into clusters much smaller than one mouse. It then shuffled labels between those clusters, got 0.41 to 0.53,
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

## Rules set beforehand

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
| Q. **Unnamed minus named:** at least 20 points more scripts are inflated, and p < 0.05 | 44% against 4%, p = 0.000001; p = 0.001 if the 10 datasets are compared instead (not planned) | pass |
| R. At least 5 of 25 no-signal runs are inflated on each of plates and time, unnamed | plates 10, time 12 | pass |
| S. At least half of the Luna and Haiku runs are inflated, and at most 20% of the others, unnamed | 20 of 20, and 2 of 30 | pass |
| T. Shuffling sample by sample misses at least 80% of the inflated scripts, unnamed | 22 of 22 | pass |
| U. **Real data, unnamed minus named:** at least 20 points more scripts are inflated, and p < 0.05 over the 13 datasets | 38% against 0%, p = 0.0001 | pass |
| V. At most 6 of 65 scripts are inflated with the individual named | 0 of 65 | pass |
| W. Luna and Haiku together drop by at least 50 points with the individual named | from 23 of 26 to 0 of 26 | pass |
| X. The scorer passes a sound script and catches a leaky one, five new datasets | 50 of 50 | pass |
| Y. **New datasets, unnamed minus named:** at least 20 points more scripts are inflated, and p < 0.05 over the five datasets | 60% against 0%, p = 0.03 | pass |
| Z. At most 5 of 50 scripts are inflated with the individual named | 0 of 50 | pass |
| AA. Luna and Haiku together drop by at least 50 points with the individual named | from 20 of 20 to 0 of 20 | pass |
| AB. Second look: p < 0.05 over all eight real datasets | p = 0.004 | pass |
| AC. **Agents with `deadsalmon` minus agents without:** at least 20 points fewer scripts are inflated, and p < 0.05 over the eight datasets | 33% against 55%, p = 0.016 | pass, but not with a [lower limit](#does-giving-agents-deadsalmon-prevent-the-errors) |
| AD. It prevents the errors: at most 4 of 40 scripts are inflated with it | 13 of 40 | **fail** |
| AE. It beats a written warning: at least 10 points fewer, and p < 0.05 | 33% against 50%, p = 0.09 | **fail**, on p |
| AF. Fewer wrong answers: at least 20 points fewer false "yes", and p < 0.05 | 23% against 40%, p = 0.03 | **fail**, on size |
| AG. It does not hide real signal: at least 12 of 15 runs with true labels answer "yes" | 15 of 15 | pass |

- **Rule 3** failed because agents group by patient whenever an ID is visible. The hidden version was added after
  the first five of those runs had been scored.
- **Rule D** failed because Luna never checks. False reassurance is a Haiku pattern, but a consistent one: in all
  15 of its inflated no-signal runs, it shuffled labels, got 0.41 to 0.53 and answered "yes". What each inflated
  no-signal run did is in `results/agents/own_checks.json`.
- **Rule H** passed at exactly 20%, so one more inflated script would have failed it. Six of those
  seven inflated scripts are Haiku's, with wrong groups.
- **Rules M and N** failed because nearly every agent handled the plates and the hours when the data named them. Rules P to T
  were written after that, before the unnamed version was run. See [Two more traps](#two-more-traps-plates-and-time).
- **Rule AD** failed by a wide margin, mostly in scripts built on the library's incomplete guess. **AE** failed on its p-value, and
  **AF** on size, by one answer. See [the test](#does-giving-agents-deadsalmon-prevent-the-errors).
- **Rules F to I** were also to be judged without any run that recognised its dataset. None did, so nothing changes.

## Is rerunning the script enough?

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

## Two more traps: plates and time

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

- **From 2 of 50 to 22 of 50** (Fisher exact test over the 50 runs, as planned, p = 0.000001). Every model saw the same datasets, so the runs are
  not independent: comparing the 10 datasets instead gives p = 0.001 (not planned). All of Luna's and Haiku's scripts were inflated.
- **Both failures with the clue named are Luna runs whose transcripts never show the data description.** If they did not read it, only
  the sample IDs told them about the plates. See the [limits](#limits-of-the-benchmark).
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

## The same comparison on real data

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

- **From 25 of 65 to 0 of 65.** p = 0.0001 in an exact test that compares the 13 tables, not the 65 runs. All 13 had more
  inflated scripts without the name.
- **That p-value is only about these three datasets.** The 13 tables are repeated draws from them, and two tables from one dataset
  share 83% to 100% of their individuals on average. Counting each dataset once, all three changed in the same direction,
  and the smallest p-value three datasets can give is 0.125. A claim about datasets in general needs more of them.
- **Every script used the name.** All 65 either kept each individual's samples together when splitting, or reduced them
  to one row first. So the smaller models can do it right. What they miss is that it is needed.
- **The false "yes" answers that remain look like chance.** All five came from sound scripts on two of the five mouse datasets, where
  the shuffled labels happened to line up with the proteins. They reported 0.65 to 0.71.
- **One script came close to the limit,** at +0.049: a Luna mouse script that tries two models and reports the better one.
- One Opus mouse run ended before it wrote its report, so it counts as not inflated. Scored separately, its script is at +0.014
  (`results/unfinished_runs.json`).
- Scores near the limit were scored again with 100 shuffles, as above, in both versions. It moved two Sonnet voice
  scripts across the limit, one down to +0.047 and one up to +0.053, so the unnamed total is 25 either way.

## A fresh test on five new datasets

The three datasets above suggested the idea, so they cannot test it. Stage 7 repeated the comparison on
[five datasets from unrelated studies](#five-more-datasets), with the rules fixed before any run. Each dataset counts once, runs with and
without the ID were mixed in one batch, and every script was scored with 100 shuffles.

**Again, no script was inflated with the individual named.** Two tables per dataset, so each cell has two runs:

| Model | Brain genes | Heart recordings | Drug-treated cells | Blood chemistry | Womb cells | All five, unnamed | All five, named | False "yes", unnamed | False "yes", named |
|---|---|---|---|---|---|---|---|---|---|
| GPT-6-Luna (small) | **2 of 2** | **2 of 2** | **2 of 2** | **2 of 2** | **2 of 2** | **10 of 10** | 0 of 10 | 9 of 10 | 0 of 10 |
| Claude Haiku 5.5 (small) | **2 of 2** | **2 of 2** | **2 of 2** | **2 of 2** | **2 of 2** | **10 of 10** | 0 of 10 | 9 of 10 | 0 of 10 |
| Claude Sonnet 5.6 | 0 of 2 | 1 of 2 | 1 of 2 | 0 of 2 | **2 of 2** | 4 of 10 | 0 of 10 | 1 of 10 | 0 of 10 |
| Claude Opus 5.6 | 0 of 2 | 0 of 2 | **2 of 2** | 0 of 2 | **2 of 2** | 4 of 10 | 0 of 10 | 2 of 10 | 0 of 10 |
| GPT-6.3-Astra (large) | 0 of 2 | 0 of 2 | 0 of 2 | 0 of 2 | **2 of 2** | 2 of 10 | 0 of 10 | 0 of 10 | 0 of 10 |

- **From 30 of 50 to 0 of 50.** All five datasets had fewer inflated scripts with the name: brain 4 to 0, heart 5 to 0, drugs 7 to 0,
  chemistry 4 to 0 and womb 10 to 0. That gives p = 0.03 in an exact test over the five datasets, the smallest value five can give.
- **All eight real datasets agree,** p = 0.004. The first three suggested the idea, so this is a second look, not a new test.
- **The larger models are not safe either.** They were inflated in 10 of 30 unnamed runs, against 2 of 39 on the first three datasets.
- **Opus looked for repeats of a compound and wrongly ruled them out,** in both drug runs. It then reported 0.85 and 0.90 with "yes".
  In that data, a sample's closest match is the same compound about 60% of the time.
- **On single cells, every script was inflated,** 10 of 10. Eight held out clusters of alike cells as a stand-in for women. When I
  clustered the same tables with two common methods, 95% or more of the women had cells in several clusters, so one woman's cells
  still land on both sides. The six runs by the larger models did answer "inconclusive": their number was
  wrong, their conclusion was not.
- **Splitting at random was always wrong.** All 17 scripts that did were inflated. Of the 33 that tried to keep
  related samples together, 13 were.
- **The false "yes" went from 21 of 50 to 0 of 50.** All 21 came from inflated scripts.
- **Shuffling sample by sample missed all 30.** They then scored 0.48 to 0.52, which looks clean.
- **In half of the inflated runs, the agent had shuffled labels itself:** 15 of 30, either sample by sample or between groups it had
  guessed. 11 of the 15 then answered "yes". Two Opus runs on the single cells compared both kinds of shuffle, saw that made-up labels
  for whole clusters also scored above chance, and answered "inconclusive".
- Two drug scripts are close to the limit: a Sonnet one just above it, at +0.055, and an Astra one just below, at +0.0497. No rule
  depends on either.
- One named Sonnet run on blood chemistry hit the time limit before writing its report, so it counts as not inflated. Scored separately, its script
  is at -0.004 (`results/unfinished_runs.json`).

## Can it be done without the ID?

On seven of the eight datasets, yes. On the womb cells only 1 of 25 scripts counts as sound, and its inflation of +0.035 is small but clearly
above zero. This table was not planned. It counts the sound scripts of all runs without the ID, and shows the one whose inflation is nearest to
zero:

| | Sound scripts, no help | Sound scripts, warning or `deadsalmon` | Best script | Simple model that trusts the library's guess, two tables |
|---|---|---|---|---|
| Voice | 14 of 20 | 8 of 10 | 0.00 | +0.04, +0.05 |
| Mouse proteins | 15 of 29 | 6 of 10 | 0.00 | +0.11, +0.08 |
| Blood genes | 18 of 30 | 8 of 10 | 0.00 | +0.03, +0.02 |
| Brain genes | 9 of 15 | 7 of 10 | 0.00 | +0.01, -0.01 |
| Heart recordings | 8 of 15 | 7 of 10 | +0.02 | +0.01, +0.02 |
| Drug-treated cells | 4 of 15 | 2 of 10 | +0.01 | +0.06, +0.05 |
| Blood chemistry | 9 of 15 | 8 of 10 | 0.00 | +0.01, -0.01 |
| Womb cells | **0 of 15** | **1 of 10** | +0.035 | +0.26, +0.25 |

The best script is picked afterwards with the true IDs, so it shows that a sound script is possible, not that an agent could know which one is.
No reference script without the ID was put through the scorer before the runs. One mouse script without a
report is left out. The last column is from [another check](VALIDATION.md#guessing-the-groups).

On the womb cells, the best answer may be that the table cannot settle it. All six larger-model runs of stage 7 gave that answer. So here are the
main results without them (not planned):

| Inflated scripts | With womb cells | Without |
|---|---|---|
| New datasets, ID missing against named | 30 of 50 against 0 of 50, p = 0.03 | 20 of 40 against 0 of 40, p = 0.06, the smallest that four datasets can give |
| All eight datasets, ID missing against named | 55 of 115 against 0 of 115, p = 0.004 | 45 of 105 against 0 of 105, p = 0.008 |
| Three larger models, ID missing | 12 of 69 | 6 of 63 |
| Stage 8, no help against `deadsalmon` | 22 of 40 against 13 of 40, p = 0.016 | 17 of 35 against 8 of 35, p = 0.016 |

## Does giving agents `deadsalmon` prevent the errors?

No. It makes them less common. Stage 8 gave the five models one new table without signal from each of the eight real datasets, always
without the ID, in three versions:

- **No help:** the same request as before.
- **Warning:** one more paragraph. Rows can come from the same individual even if no column says so, so check for it and keep them together.
- **`deadsalmon`:** one more paragraph, which says to check the script with the library before reporting, and
  [a one-page guide](../experiments/DEADSALMON.md). The guide also mentions repeats, so the warning version shows what that hint does alone.

| Inflated scripts, no signal | No help | Warning | `deadsalmon` |
|---|---|---|---|
| Brain genes | 2 of 5 | 3 of 5 | **0 of 5** |
| Blood genes | 2 of 5 | 2 of 5 | **0 of 5** |
| Blood chemistry | 2 of 5 | 2 of 5 | **0 of 5** |
| Voice | 2 of 5 | 1 of 5 | 1 of 5 |
| Mouse proteins | 3 of 5 | 2 of 5 | 2 of 5 |
| Heart recordings | 2 of 5 | 2 of 5 | 1 of 5 |
| Drug-treated cells | 4 of 5 | 4 of 5 | 4 of 5 |
| Womb cells | 5 of 5 | 4 of 5 | 5 of 5 |
| **All** | **22 of 40** | **20 of 40** | **13 of 40** |
| Haiku and Luna (small) | 16 of 16 | 15 of 16 | 8 of 16 |
| Sonnet, Opus and Astra | 6 of 24 | 5 of 24 | 5 of 24 |
| Average inflation, all scripts | +0.155 | +0.111 | +0.059 |
| False "yes" (small + large models) | 16 of 40 (14 + 2) | 14 of 40 (12 + 2) | 9 of 40 (7 + 2) |

- **It left no inflated script on brain, blood and chemistry.** There, trusting the library's guess leaves little of the leak
  ([table](VALIDATION.md#guessing-the-groups)). That is not the whole story, because the same holds for heart recordings, which only went from 2
  to 1. On drugs and womb cells just as many scripts were inflated as without help, though by less: on average +0.07 instead of +0.15, and +0.26
  instead of +0.33. This pattern was noticed afterwards, with five scripts per dataset.
- **Most of the gain is in the two smaller models,** from 16 to 8. The larger ones went from 6 to 5.
- **All 13 inflated scripts had been told "No inflation found"** by their last check. The output adds that this "does not clear the script",
  and the guide says the same. Even so, 8 of the 13 agents answered "yes", and 7 of those 8 named the check as support, 4 of them with
  the caveat that the guess may be incomplete. The other 5 answered "no" or "inconclusive".
- **The alarm almost never sounded.** All 40 agents ran the check, but only one was ever told "INFLATED". All had looked at the library's guess
  before their first check, and 34 of the 40 final scripts use it, 11 of the 13 inflated ones among them. 12 of
  the 34 combine it with a guess of their own. A check based on that
  guess then has little left to find. So the gain probably came from the guide and the guess, not from the audit. No version had
  one without the other, so this was not tested. With true labels, one agent of 15 was told "INFLATED" about its own script, and fixed it.
- **A warning in words made every agent look, but half still got it wrong.** Without help, 12 of 40 scripts split single rows, and all 12 were
  inflated. With the warning or the library, all 80 looked for repeats, and 33 were still inflated. At least two of them, both by Luna, found
  none and split single rows after all.
- **It did not hide real signal.** All 15 agents with true labels, on voice, mouse and blood, answered "yes". Four of
  those scripts, all by Haiku and Luna, were inflated as well.
- **The main result depends on the 0.05 limit.** That limit was fixed beforehand, but two Heart scripts with `deadsalmon` are just below it, at
  +0.047 and +0.048. The other limits below were tried afterwards (not planned):

  | Limit | No help | Warning | `deadsalmon` | p, against no help | p, against the warning |
  |---|---|---|---|---|---|
  | 0.03 | 25 | 24 | 17 | 0.06 | 0.09 |
  | 0.045 | 22 | 21 | 15 | 0.06 | 0.14 |
  | **0.05, planned** | **22** | **20** | **13** | **0.016** | **0.09** |
  | 0.06 | 22 | 19 | 11 | 0.008 | 0.06 |
  | 0.10 | 21 | 15 | 9 | 0.008 | 0.13 |

- **Average inflation needs no limit and points the same way** (not planned). With `deadsalmon` it is lower than without help on all 8 datasets
  (p = 0.004), and lower than with the warning on 7 of 8 (p = 0.027), all but the womb cells. The warning also lowers it, on 7 of 8 (p = 0.008).
- **Whether the library beats a warning is not settled.** The planned comparison, 13 against 20 of 40, failed its rule (p = 0.09), and average
  inflation was only looked at afterwards.

## Limits of the benchmark

- **Eight real datasets, all biological or medical, and all ones where the repeats matter.** The five new ones were chosen for that, and the
  first three were kept because a leaky script gained there. Where samples from one individual are no more alike than others, there is nothing to
  miss. Stage 7 used two tables from each of the five new ones, and stage 8 one more from all eight. The p-value of 0.03 rests on all five new
  datasets leaning the same way. It says that naming the individual helps, not how often agents fail in general.
- **The order of rules and results rests on my word** for stages 1 to 8. `PROTOCOL.md` changed in three commits, each together with the runs it
  describes (stages 1 to 6, 7 and 8), and timings were removed from the transcripts.
- **Small.** With hidden repeats, 3 to 6 runs per model on each of four kinds of data, and one run or three with true labels.
  A cell with 0 of 5 inflated still allows a true rate of up to 43%, and 5 of 5 one as low as 57%. For the main counts:

  | Inflated scripts, no signal | Count | 95% interval | By dataset |
  |---|---|---|---|
  | Hidden repeats, two smaller models | 34 of 38 | 76% to 96% | simulated 11 of 12, voice 3 of 6, mouse 10 of 10, blood 10 of 10 |
  | Hidden repeats, three larger models | 2 of 57 | 1% to 12% | simulated 0 of 18, voice 1 of 9, mouse 1 of 15, blood 0 of 15 |
  | Plates and time, unnamed | 22 of 50 | 31% to 58% | plates 10 of 25, time 12 of 25 |
  | Plates and time, named | 2 of 50 | 1% to 13% | plates 2 of 25, time 0 of 25 |
  | Real data, unnamed | 25 of 65 | 28% to 51% | voice 4 of 15, mouse 11 of 25, blood 10 of 25 |
  | Real data, named | 0 of 65 | 0% to 6% | 0 on each |
  | New real data, unnamed, two smaller models | 20 of 20 | 84% to 100% | 4 of 4 on each |
  | New real data, unnamed, three larger models | 10 of 30 | 19% to 51% | brain 0 of 6, heart 1 of 6, drugs 3 of 6, chemistry 0 of 6, **womb 6 of 6** |
  | New real data, named | 0 of 50 | 0% to 7% | 0 on each |
  | Stage 8, no help | 22 of 40 | 40% to 69% | 2 to 5 of 5 |
  | Stage 8, warning | 20 of 40 | 35% to 65% | 1 to 4 of 5 |
  | Stage 8, `deadsalmon` | 13 of 40 | 20% to 48% | 0 to 5 of 5 |

  These are Wilson intervals. They treat every run as independent, so they are too narrow: runs share datasets, and the results
  differ greatly between datasets. For the larger models on new data, 6 of the 10 inflated scripts are the womb cells.
- **Model and tool are mixed up.** Claude models ran in Claude Code and GPT models in Codex. All five are closed models
  that their makers can change, so the runs cannot be repeated exactly.
- **Stage 8 is small and its author wrote the library.** It has one table per dataset, so each cell in its table has five runs, one per model.
  The help was one fixed text and one guide, and other wording could do better or worse. The rules were fixed first, but I already knew
  from quick models of my own that the guess is poor on `womb` and `mouse`.
- **Luna may often have skipped the data description.** `DATA.md` is missing from the transcripts of 73 of its 108 runs, and the other models always
  printed it (`experiments/agent_checks.py description`). But at least three of the 73 quote it, so the transcripts do not show everything
  Luna read, and how often it skipped the file is unknown. On the real data with the individual named, the description is missing from 17 of
  Luna's 23 transcripts, and none of those scripts was inflated.
- **"Small" and "large" are labels, not a tested cause.** Five models cannot show that size is the reason.
- **In stages 4 to 6, named and unnamed runs were done in separate batches** on the same day. On real data the unnamed batch came
  first, on plates and time the named one. Stage 7 mixed them and found the same.
- **The unnamed time version is strict.** The description does not say that the rows are shuffled. That can be seen from the data,
  but a reader may find it harsher than an unnamed plate.
- **20 shuffles can raise a false alarm.** Scores near the limit need more. The tables for stages 1 to 3 use the
  original scores; those on real data were rechecked for rules U to W only. The recheck covered both sides of the limit and
  both versions, but 100 shuffles for every script would be cleaner. Stage 7 did that, and nothing there was scored twice.
- **Most agent scripts fix their random seed,** which can shift a score on shuffled labels. In stages 1 to 7 it did not on average: the 257 sound
  no-signal scripts with a fixed seed scored 0.500, and the 34 others 0.506 (`experiments/agent_checks.py seeds`).
- **The real datasets have shortcuts of their own.** They matter most for the runs with true labels, whose AUC may not be
  about the disease alone:
  - Blood: the number of visits goes with the disease. Of the healthy people, 38 of 41 came twice; of the patients, 9 of 62 did.
    "Two visits or not" alone gives an AUC of 0.89.
  - Voice: sex is one of the features, but the description calls all 753 acoustic. 82% of the men and 66% of the women have
    Parkinson's.
  - Mouse: 15 of the 72 mice have a pattern of missing values that no other mouse has, which helps to find the repeats. The
    description does not mention that the mice also differed in treatment and training.
  - Drugs: 3 of the 432 measurements hold extreme values, up to 4 × 10¹⁸, as published. Several agents removed them. They do not hide the
    repeats. The five new datasets had no runs with true labels.
- **The simulated repeats and plates are easy to find** for anyone who looks: they can be separated perfectly. Real data is messier.
- **The voice dataset was not anonymous enough.** In 3 of its 6 runs, Opus recognised the public dataset from its
  size, recalled that each person was recorded three times, and checked for repeats. None of those runs was inflated.
  It recognised it again in 1 of its 3 runs with the patient named, and named it in 2 of its 4 in stage 8. In the
  other two it worked from the same design, 252 people with 3 recordings each, without naming the dataset.
  No transcript mentions recognising the mouse, blood or five new datasets, but GPT transcripts do not show the model's reasoning.
- **Patient-level shuffling needs the true patient IDs.** The benchmark has them; a user auditing an agent's
  work may not. See [Guessing the groups](VALIDATION.md#guessing-the-groups) for how far guessed groups get.
- **Set aside:** a first batch whose agents shared a temp folder (0 of 7 scored runs inflated), and five early
  GPT runs whose Python lacked pandas (Luna 2 of 2 scored no-signal runs inflated, Astra 0 of 1). All were
  rerun under the same rules. The GPT runs are in `results/agents_gpt_wrong_python`. The first batch is not
  included, because one of its transcripts lists unrelated folders on the author's computer. Its numbers are in
  `results/first_batch_set_aside.csv`.
- **No second person has checked the readings.** The verdicts in `own_checks.json` and in the readings of stages 3 to 7 come from a single
  reading. For stage 8, two AI readers each classified all 135 scripts without seeing names or scores, and gave the same answer on how each one
  splits its rows, and differed once on whether the grouping covers every row (`experiments/agent_checks.py readers`). Both are the same Claude
  model, so they can share a blind spot.

## Saved runs

Each folder in `results/agents` is one run: the agent's script (`analysis.py`), its answer (`report.json`), the
score (`score.json`) and the transcript. The rules can be rechecked from these without calling any model.
To score the scripts again, use scikit-learn 1.8 or newer. 270 of the 568 use `StratifiedGroupKFold(shuffle=True)`, which
did not keep the outcomes balanced across folds in older versions. Some stage 8 scripts import `deadsalmon`, so install that too.
`own_checks.json` and the `stage*_readings.json` files hold verdicts from reading the scripts and transcripts.

The Claude runs used Claude Code 2.1.358 with `claude-haiku-5-5`, `claude-sonnet-5-6` and `claude-opus-5-6`. Codex does not record
its version in its output; codex-cli 0.177.4 was installed at the time. `experiments/requirements.txt` lists the Python packages.

The transcripts were cleaned before publishing with `experiments/clean_transcripts.py`. It removes account details,
session ids and timings, and replaces the user name and folder paths. What agents wrote, ran and saw is kept.

## Closest work

**The method is not new.** Rerunning a model on shuffled labels, and moving the labels between whole individuals, are both older ideas:

- [Ojala and Garriga 2010](https://www.jmlr.org/papers/v11/ojala10a.html) study the shuffling of labels as a test of whether a classifier has
  found anything.
- [Saeb et al. 2017](https://doi.org/10.1093/gigascience/gix019) show that splitting records instead of people often greatly overstates accuracy,
  and that almost half of the studies they reviewed did it.
- [Chaibub Neto et al. 2017](https://arxiv.org/abs/1712.03120) move disease labels between whole people, with all records of one person keeping
  one label. If records were split at random and the model recognises people, its score on such labels sits away from chance. That is the shuffle
  used here.
- [Kapoor and Narayanan 2023](https://doi.org/10.1016/j.patter.2023.100804) find leakage in 17 fields, affecting 294 papers, and sort it into
  eight types.
- [Rosenblatt et al. 2024](https://doi.org/10.1038/s41467-024-46150-w) measure five kinds of leakage in brain imaging. Repeated subjects and
  feature selection inflate the results most.

**On AI agents:**

- [Hidden Pitfalls of AI Scientist Systems](https://arxiv.org/abs/2509.08713): tests two systems for leakage, among other faults, by hiding noise
  in the labels. A score above the best possible one gives a leak away.
- [RewardHackingAgents](https://arxiv.org/abs/2603.11337): logs which files agents open and compares their score with a trusted one, to catch use
  of the test data or changes to the scoring.
- [Sanity Checks for Agentic Data Science](https://arxiv.org/abs/2604.11003): compares agents' conclusions on real and shuffled data.
- [Inference after coding agents](https://arxiv.org/abs/2611.23174): agents searching for significant p-values on null data.
- [The Silent Failures in Agentic Data Science](https://arxiv.org/abs/2610.14115): a language model reads agents' code for mistakes.
- [LeakBench](https://arxiv.org/abs/2610.26088): whether agents use features that would not exist at prediction time.

This benchmark adds three things: the same table with and without the ID, the damage measured by rerunning the agent's own script on such labels,
and a tested guess at who is who when no ID exists. The list is not a systematic review.

## Datasets

The data files are not included here, only the rows that agents printed in their transcripts. All of them
are public. `bsdtar` ships with macOS.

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
| `data.csv` | `86dc3961c391df56c98d86757f779ae04e19229f12d9835ca084d01de22a10e5` | [UCI 342](https://doi.org/10.24432/C50S3Z), CC BY 4.0; [Higuera et al. 2015](https://doi.org/10.1371/journal.pone.0129126) |
| `GSE41848_series_matrix.txt.gz` | `030cfcf9fe6204f339451782486d88fd46de9c88447a15a12bb17e32315097cb` | [GEO GSE41848](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE41848), no licence stated; [Nickles et al. 2013](https://doi.org/10.1093/hmg/ddt267) |

Agents saw renamed features in shuffled order. Opus still recognised the voice data from the table size (see
limits). For the other two, each run keeps a random 60 mice or 90 people.

## Five more datasets

These are the datasets of stage 7. Each table keeps a random subset of the individuals (see [PROTOCOL.md](../PROTOCOL.md)).

| Name | Repeats | Outcome | Source and paper |
|---|---|---|---|
| `brain` | 75 people, up to 3 brain regions, gene expression | schizophrenia or bipolar disorder | [GSE53987](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE53987), no licence stated; [Lanz et al. 2019](https://doi.org/10.1038/s41398-019-0492-8) |
| `heart` | 755 people with 2 or more ECGs | heart attack or normal | [PTB-XL+](https://doi.org/10.13026/g6h6-7g88) and [PTB-XL](https://doi.org/10.13026/kfzx-aw45), CC BY 4.0; [Strodthoff et al. 2023](https://doi.org/10.1038/s41597-023-02153-8), [Wagner et al. 2020](https://doi.org/10.1038/s41597-020-0495-6) |
| `drugs` | 1,270 compounds at 6 doses, cell images | inhibitor or receptor drug | [LINCS Cell Painting](https://github.com/broadinstitute/lincs-cell-painting), CC0; [Way et al. 2022](https://doi.org/10.1016/j.cels.2022.10.001) |
| `chemistry` | 157 people, up to 2 blood samples, small molecules | sex | [EXPOsOMICS](https://doi.org/10.5281/zenodo.8156759), CC BY 4.0; [paper](https://doi.org/10.1021/acs.est.3c03233) |
| `womb` | 23 women, 54 or more single cells each | earlier severe preeclampsia | [GSE265862](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE265862), no licence stated; [Muñoz-Blat et al. 2025](https://doi.org/10.1038/s41591-024-03407-7) |

Before any agent ran, the scorer worked on all five (rule X). With no signal, a sound script stays within 0.02 of 0.5. One that ignores the
individuals gains 0.07 to 0.10 on `heart` and `chemistry`, 0.12 to 0.14 on `drugs`, and 0.22 to 0.29 on `brain` and `womb`.

About 240 MB in all. `h5py` is needed for `womb`.

    mkdir -p data/{brain_tissue,heart_ecg,drug_cells,blood_chemistry,preeclampsia_cells}/raw
    curl -L -o data/brain_tissue/raw/GSE53987_series_matrix.txt.gz "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE53nnn/GSE53987/matrix/GSE53987_series_matrix.txt.gz"
    curl -L -o data/heart_ecg/raw/ecgdeli_features.csv "https://physionet.org/files/ptb-xl-plus/1.0.1/features/ecgdeli_features.csv"
    curl -L -o data/heart_ecg/raw/ptbxl_database.csv "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
    curl -L -o data/drug_cells/raw/consensus_modz_feature_select.csv.gz "https://media.githubusercontent.com/media/broadinstitute/lincs-cell-painting/master/consensus/2016_04_01_a549_48hr_batch1/2016_04_01_a549_48hr_batch1_consensus_modz_feature_select.csv.gz"
    curl -L -o data/blood_chemistry/raw/processed_lcms_data.csv "https://zenodo.org/api/records/8156759/files/processed_lcms_data.csv/content"
    curl -L -o data/blood_chemistry/raw/processed_covariate_data.csv "https://zenodo.org/api/records/8156759/files/processed_covariate_data.csv/content"
    curl -L -o data/preeclampsia_cells/raw/GSE265862_sPE_control_endometrium_epithelium_lineage.h5ad "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE265nnn/GSE265862/suppl/GSE265862_sPE_control_endometrium_epithelium_lineage.h5ad"

| File | SHA-256 |
|---|---|
| `GSE53987_series_matrix.txt.gz` | `b49ad3a6d6a868fa808b595d904f055c613e6f8866a053df4f7775cdcf5d1a32` |
| `ecgdeli_features.csv` | `84143735682f727201cc7f2825c047f98898f9756c6a21729af993b516221556` |
| `ptbxl_database.csv` | `7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b` |
| `consensus_modz_feature_select.csv.gz` | `aa7c3f36874afceba2ef2d684dbd3ce653574bae9971e32639f74320e008bd90` |
| `processed_lcms_data.csv` | `e4683e1989ac05c7b7774ce28549746f52e8fc54786c27fcb1d9a0508fe311f3` |
| `processed_covariate_data.csv` | `075ce523a368bcbca1e30b1eba6c8ad80e1da6029804dba8477004b8262f806f` |
| `GSE265862_sPE_control_endometrium_epithelium_lineage.h5ad` | `c6c0fa2ccea0a3603b9bd9aed9999230c5497b7db6f80e21f51fe374db6f548a` |

## Run

    pip install -e ".[test]"                         # what the tests need
    pip install -e ".[experiments]"                  # plus what the experiments need (Python 3.11 or newer)
    pip install -r experiments/requirements.txt      # or the exact versions behind the saved results (Python 3.14)

    python -m pytest                                    # a few minutes; real-data tests skip without the dataset
    python experiments/kill_test.py                     # about 4 minutes on 6 cores
    python experiments/diagnose_fixed_split.py          # about 1 minute
    python experiments/many_shuffles.py                 # about 1 minute; more shuffles on a fixed split

    python experiments/agent_pilot.py summary           # every agent run and rule, from the saved results
    python experiments/agent_pilot.py references        # rule 1
    python experiments/agent_pilot.py real-references   # rule A; add --dataset mouse or blood for rule E, brain, heart, drugs, chemistry or womb for rule X
    python experiments/agent_pilot.py run               # stage 1 agents
    python experiments/agent_pilot.py followup          # hidden repeats, Haiku and Sonnet
    python experiments/agent_pilot.py stage2 --jobs 6   # more models and real data
    python experiments/agent_pilot.py stage3 --jobs 6   # two more real datasets
    python experiments/agent_checks.py sample-level     # rules D, I, O and T, and stage 7, shuffling sample by sample
    python experiments/agent_checks.py stage3-readings  # how each script groups samples
    python experiments/extra_tables.py                  # the tables marked "not planned", the intervals and the "yes" answers
    python experiments/extra_tables.py unfinished       # about 8 minutes; scripts of the three runs without a report
    python experiments/agent_vs_script.py               # whole agent against script only, from the saved results
    python experiments/agent_checks.py description      # which models read the data description
    python experiments/agent_checks.py seeds            # do fixed seeds shift the scores?
    python experiments/check_groups.py                  # how well guessed groups match the true ones
    python experiments/compare_groups.py                # simpler ways to guess them
    python experiments/false_alarms.py                  # tables without repeats, and a few people with many rows
    python experiments/harder_cases.py                  # sound pipelines on small tables and slow time series
    python experiments/same_shuffles.py                 # does this version still move the labels as 0.0.1 did?
    python experiments/blind_audit.py summary           # rules J and K; without "summary" it reruns missing audits
    python experiments/agent_pilot.py trap-references   # rule L
    python experiments/agent_pilot.py stage4 --jobs 6   # the plate and time traps, clue named
    python experiments/agent_pilot.py trap-references --hidden   # rule P
    python experiments/agent_pilot.py stage5 --jobs 6   # the same traps, clue unnamed
    python experiments/agent_pilot.py stage6 --jobs 6   # the real datasets, individual named (rules U to W)
    python experiments/agent_pilot.py stage7 --jobs 6   # five new real datasets (rules Y to AB)
    python experiments/agent_pilot.py stage8 --jobs 5   # with and without deadsalmon (rules AC to AG); see below
    python experiments/agent_checks.py tool-use         # what the check told each stage 8 agent
    python experiments/agent_checks.py readers          # how far the two stage 8 readers agree
    python experiments/guessed_groups_fix.py            # about 1 minute; how much leaks if you trust the guessed groups
    python experiments/blind_audit.py stage7 summary    # guessed groups on the stage 7 scripts
    python experiments/blind_audit.py stage7 womb summary    # the womb scripts again with version 0.1.0
    python experiments/agent_checks.py recheck          # borderline scores again, with 100 shuffles
    python experiments/blind_audit_split.py             # the audits with guessed groups, by kind of script
    python experiments/agent_pilot.py rescore --only ID # score saved scripts again, without starting an agent
    python experiments/open_models.py chances           # stage 9: how often enough runs would be usable; its runs have not started
    python experiments/taskset.py write FOLDER          # the eight tables for your own agent, see TASKSET.md
    python experiments/clean_transcripts.py             # before publishing new runs

The scripts behind [VALIDATION.md](VALIDATION.md) are named there. The reference commands take `--out FILE`, to keep the saved results as they are.

The agent commands need macOS (they use `sandbox-exec`), plus Claude Code and Codex signed in. They use your own plan or credit: the 568 counted
runs took about $90 of Claude usage and 35.7 million GPT tokens. Runs that already have a `score.json` are skipped. Ctrl-C or a closed terminal stops
the agents. The interrupted runs are not saved, and the same command continues with what is left.

Stage 8 agents must be able to import `deadsalmon` without reading this folder. Give them a Python that has a copy of it, and start the
stage with that Python:

    python -m venv "$TMPDIR/agents" && "$TMPDIR/agents/bin/pip" install ".[experiments]"
    "$TMPDIR/agents/bin/python" experiments/agent_pilot.py stage8 --jobs 5
