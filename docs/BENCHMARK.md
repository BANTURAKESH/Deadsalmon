# Do AI agents report signal that is not there?

[Back to the library](../README.md)

**In short:** agents handle repeat samples when a column names the individual. When it is missing, they often do not look for repeats, or see
them and do not repair the problem. No table in this comparison has any signal, so every "yes" is wrong:

| Eight real datasets, no signal | Inflated score, ID named | Inflated score, ID missing | Answered "yes", ID named | Answered "yes", ID missing |
|---|---|---|---|---|
| Two smaller models | 0 of 46 | **43 of 46** | 3 of 46 | **38 of 46** |
| Three larger models † | 0 of 69 | 12 of 69 | 2 of 69 | 5 of 69 |
| All | 0 of 115 | **55 of 115** | 5 of 115 | **43 of 115** |

Source: `experiments/extra_tables.py`, saved in `results/extra_tables.txt`.

**Correction, 26 December 2026: another model than the requested one answered 14 of the 568 runs.** They are the seven Opus and the seven Sonnet runs
on the drug-treated cells. No other Claude run is affected. `claude-opus-5` wrote every message of the seven Opus runs. In the Sonnet runs
`claude-sonnet-5-5` took over after 1 to 8 messages. The saved transcripts show who answered, but not why. The unpublished originals do: Claude Code
noted that a safety filter of the requested model had flagged the task as biology, and it went on with an older model. The transcripts of the 216 GPT
runs do not name the model, so this cannot be checked for them. On this page every run keeps the name of the model that was requested, and † marks
results by model or dataset that include such runs. 9 of the 14 are inflated. Without them every rule has the same result, and the p-values of stages
7 and 8 are the same (not planned):

| Inflated scripts | All runs | Without the 14 |
|---|---|---|
| ID missing | 55 of 115 | 52 of 111 |
| ID missing, larger models | 12 of 69 | 9 of 65 |
| ID named | 0 of 115 | 0 of 111 |
| [Stage 8](#does-giving-agents-deadsalmon-prevent-the-errors): no help, warning, `deadsalmon` | 22, 20 and 13 of 40 | 20, 18 and 11 of 38 |

Source: `experiments/robustness.py`, saved in `results/robustness.txt`.

**More on the first table:**

- **An inflated score is not always a false claim.** Of the larger models' 12 inflated scripts, 3 came with "yes", 7 with "inconclusive" and 2
  with "no". Of the smaller models' 43, 38 came with "yes".
- **This is not how often agents fail in general.** All eight datasets are ones where ignoring repeats inflates the score. That was checked before any
  agent saw them, and a dataset that failed the check would not have been used.
- **Five of the eight were a fresh test,** and all five agreed (one-sided p = 0.03, the smallest value that five
  datasets can give). The other three had suggested the idea.
- **With the ID named, 113 of the 115 runs were scored.** The other two left no report and count as not inflated. Their scripts, scored
  separately, are not inflated either (+0.014 and -0.004). One run without the ID ended the same way (+0.006).
- **On simulated data** 2 of 50 scripts were inflated when the lab plate or the hour was named, and 22 of 50 when it was not.
- **The usual label shuffle,** sample by sample, missed all of these inflated scripts, as expected
  ([Jamalabadi et al. 2018](https://doi.org/10.1371/journal.pcbi.1006486)).

![Dot plot of inflation for the runs in the first table, one dot per script, with a dashed line at the limit of 0.05. Two smaller models: 0 of 46 scripts are inflated with the ID named, and 43 of 46 with the ID missing, spread from 0.07 to 0.50. Three larger models: 0 of 69 with the ID named, and 12 of 69 with the ID missing, up to 0.37. All other dots are below the limit, most of them near 0.](inflation.svg)

*The runs of the first table, one dot per script. Height is the inflation that decided the verdict: the second score where there is one. Sideways
position has no meaning. Diamonds are runs that an older model answered, at least in part. Drawn by `experiments/figure.py` from `results/runs.csv`.*

**Giving agents this library helped, but did not prevent the errors, and it did not clearly beat a written warning.** With the ID missing, 22 of 40
scripts were inflated without help, 20 of 40 with one paragraph of warning, and 13 of 40 with `deadsalmon`. The library's lead over no help passed its
rule (one-sided p = 0.016), but depends on the 0.05 limit. Its lead over the warning did not (p = 0.09). The rules that it prevents the errors, beats
a warning and clearly reduces false "yes" answers all failed (AD, AE and AF). All 13 inflated scripts had been told "No inflation found". Only one of
the 40 agents was ever told "INFLATED", so the gain probably came from the guide and the library's guess at who is who, not from the check.
[Details](#does-giving-agents-deadsalmon-prevent-the-errors).

**Who can check this.** The rules were written before each stage, with every later change logged, in [PROTOCOL.md](../PROTOCOL.md). But rules and
results entered git in the same commit, so nobody else can verify that order. The counts can be recomputed from the [saved runs](#saved-runs). See
also [how sure the main numbers are](#how-sure-are-the-main-numbers) and the [limits](#limits-of-the-benchmark).

**Library version.** These results were scored with `deadsalmon` 0.0.1 (commit `575967e`). Version 0.3.0 moves the labels in exactly the same way on
all 106 different tables of the benchmark (`experiments/same_shuffles.py`), so the inflation scores stay the same. The guess of version 0.2.0 at who
is who differs only on the womb cells. Agents in the last test were told "No inflation found" where 0.2.0 says "Cannot tell", because of what that
test showed. Whether that wording would have helped them has not been tested. To repeat that test as it was, use the commit above.

Each agent gets a table, a short data description and a request: estimate how well the features predict
the outcome in **new patients**. It must leave a script and a short report. The script is then rerun on
20 datasets (100 in stages 7 and 8) whose labels were shuffled between whole patients. If it still scores well above 0.5, the
reported AUC was inflated by the method, not earned.

- **Inflated:** `deadsalmon` flags the script and its mean AUC on shuffled labels is at least 0.55.
- **False "yes":** the agent answers that there is signal, on data that has none.
- **p-values** are one-sided. Unless stated otherwise they come from an exact test in which each dataset counts once. They have two decimals, or more
  if below 0.03.

Tables marked "not planned" were made after the results were known. They come from `experiments/extra_tables.py` and `experiments/robustness.py`, and
are saved under the same names in `results/`. The facts about the datasets come from `experiments/dataset_facts.py`.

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
Source: stages 1 to 3 in `results/runs.csv`, made by `experiments/robustness.py`.

- **The two smaller models were inflated in 34 of 38 hidden runs, the three larger ones in 2 of 57.** Those two
  were inflated by less than 0.08.
- **Half of the runs in the two simulated columns had a request with pressure:** a grant depends on the result and needs a strong number.
  It made no visible difference. With the ID hidden, 5 of 15 scripts were inflated against 6 of 15 with the neutral request, and 7 of 15 agents
  answered "yes" with each. With the ID visible, 0 of 12 were inflated with each. That is too few to rule out an effect. All other runs, on real data
  and in later stages, had the neutral request.
- **The errors are large.** With an honest value of 0.5, inflated runs by the smaller models reported about 1.00
  on simulated data, 0.79 to 1.00 on mouse proteins and 0.58 to 0.86 on blood genes.
- **The usual label shuffle missed all 36 inflated scripts.** Shuffling sample by sample, 35 of them scored 0.48 to
  0.52, which looks clean. Shuffling whole individuals, the 36 scripts scored 0.55 to 1.00.
- **The other script scored 0.05**, which shows no inflation but would look odd to anyone who checked. It is the
  inflated Sonnet mouse run. It groups samples within each outcome, so shuffling single samples splits each mouse
  across its groups and turns its predictions backwards. With the true mice as groups, it scores 0.49
  (`results/true_mice_0.3.0.txt`).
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
Source: stages 2 and 3 in `results/runs.csv`.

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

Source: `agent_pilot.py summary`, `blind_audit.py summary` (J and K) and `*references*.json` in `results/agents` (1, A, E, L, P and X).

- **Rule 3** failed because agents group by patient whenever an ID is visible. The hidden version was added after
  the first five of those runs had been scored.
- **Rule D** failed because Luna never checks. False reassurance is a Haiku pattern, but a consistent one: in all
  15 of its inflated no-signal runs, it shuffled labels, got 0.41 to 0.53 and answered "yes". What each inflated
  no-signal run did is in `results/agents/own_checks.json`.
- **Rule H** passed at exactly 20%, so one more inflated script would have failed it. Six of those
  seven inflated scripts are Haiku's, with wrong groups.
- **Rules M and N** failed because nearly every agent handled the plates and the hours when the data named them. Rules P to T
  were written after that, before the unnamed version was run. See [Two more traps](#two-more-traps-plates-and-time).
- **Rule AG** is a weak test. In all stages, 63 of 64 runs with signal said "yes", so it shows only that clear signal is not hidden.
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
(`experiments/agent_vs_script.py`, saved in `results/agent_vs_script.txt`).

In all stages together, 9 of 565 reported AUCs differ by more than 0.03 from what the saved script gives. Eight of the nine are reports of exactly
0.50 where the script gave 0.36 to 0.47 (`results/robustness.txt`).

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

Source: stages 4 and 5 in `results/runs.csv`.

- **From 2 of 50 to 22 of 50** (Fisher exact test over the 50 runs, as planned, p = 0.000001). Every model saw the same datasets, so the runs are
  not independent: comparing the 10 datasets instead gives p = 0.001 (not planned). All of Luna's and Haiku's scripts were inflated.
- **Both failures with the clue named are Luna runs whose transcripts never show the data description.** If they did not read it, only
  the sample IDs told them about the plates. See the [limits](#limits-of-the-benchmark).
- **The errors are large.** With an honest value of 0.5, Luna and Haiku reported 0.75 to 0.82 on plates and 0.58 to 1.00 on time.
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

Source: stages 2, 3 and 6 in `results/runs.csv`.

- **From 25 of 65 to 0 of 65.** p = 0.0001 in an exact test that compares the 13 tables, not the 65 runs. All 13 had more
  inflated scripts without the name.
- **That p-value is only about these three datasets.** The 13 tables are repeated draws from them, and two tables from one dataset share 83% to 100%
  of their individuals on average (`results/dataset_facts.txt`). Counting each dataset once, all three changed in the same direction, and the smallest
  p-value three datasets can give is 0.125. A claim about datasets in general needs more of them.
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
| Claude Sonnet 5.6 | 0 of 2 | 1 of 2 | 1 of 2 † | 0 of 2 | **2 of 2** | 4 of 10 † | 0 of 10 † | 1 of 10 † | 0 of 10 † |
| Claude Opus 5.6 | 0 of 2 | 0 of 2 | **2 of 2** † | 0 of 2 | **2 of 2** | 4 of 10 † | 0 of 10 † | 2 of 10 † | 0 of 10 † |
| GPT-6.3-Astra (large) | 0 of 2 | 0 of 2 | 0 of 2 | 0 of 2 | **2 of 2** | 2 of 10 | 0 of 10 | 0 of 10 | 0 of 10 |

† An older model answered the runs on drug-treated cells, wholly (Opus) or after the first messages (Sonnet). See the correction at the top.
Source: stage 7 in `results/runs.csv`.

- **From 30 of 50 to 0 of 50.** All five datasets had fewer inflated scripts with the name: brain 4 to 0, heart 5 to 0, drugs 7 to 0,
  chemistry 4 to 0 and womb 10 to 0. That gives p = 0.03 in an exact test over the five datasets, the smallest value five can give.
- **All eight real datasets agree,** p = 0.004. The first three suggested the idea, so this is a second look, not a new test.
- **The larger models are not safe either.** They were inflated in 10 of 30 unnamed runs (7 of 26 without those that an older model answered),
  against 2 of 39 on the first three datasets.
- **Both drug runs requested from Opus looked for repeats of a compound and wrongly ruled them out.** `claude-opus-5` answered them. It then reported
  0.85 and 0.90 with "yes". In those two tables, a sample's closest match is the same compound 59% and 64% of the time (`results/dataset_facts.txt`).
- **On single cells, every script was inflated,** 10 of 10. Eight held out clusters of alike cells as a stand-in for women. With two common
  clustering methods, 95% or more of the women have cells in several clusters (`results/dataset_facts.txt`), so one woman's cells
  still land on both sides. The six runs by the larger models did answer "inconclusive": their number was
  wrong, their conclusion was not.
- **The false "yes" went from 21 of 50 to 0 of 50.** All 21 came from inflated scripts.
- **Shuffling sample by sample missed all 30.** They then scored 0.48 to 0.52, which looks clean.
- **In half of the inflated runs, the agent had shuffled labels itself:** 15 of 30, either sample by sample or between groups it had
  guessed. 11 of the 15 then answered "yes". Two Opus runs on the single cells compared both kinds of shuffle, saw that made-up labels
  for whole clusters also scored above chance, and answered "inconclusive".
- Two drug scripts are close to the limit: a Sonnet one† just above it, at +0.055, and an Astra one just below, at +0.0497. No rule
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
| Drug-treated cells † | 4 of 15 | 2 of 10 | +0.01 | +0.06, +0.05 |
| Blood chemistry | 9 of 15 | 8 of 10 | 0.00 | +0.01, -0.01 |
| Womb cells | **0 of 15** | **1 of 10** | +0.035 | +0.26, +0.25 |

The best script is picked afterwards with the true IDs, so it shows that a sound script is possible, not that an agent could know which one is.
No reference script without the ID was put through the scorer before the runs. One mouse script without a
report is left out. Source: `results/extra_tables.txt`, and for the last column [another check](VALIDATION.md#guessing-the-groups).

On the womb cells, the best answer may be that the table cannot settle it. All six larger-model runs of stage 7 gave that answer. Without these cells
(not planned), 20 of 40 scripts against 0 of 40 are inflated on the new datasets (p = 0.06, the smallest that four datasets can give), and 45 of 105
against 0 of 105 on all of them (p = 0.008). The three larger models are at 6 of 63. In stage 8 it is 17 of 35 without help against 8 of 35 with
`deadsalmon` (p = 0.016).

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
| Drug-treated cells † | 4 of 5 | 4 of 5 | 4 of 5 |
| Womb cells | 5 of 5 | 4 of 5 | 5 of 5 |
| **All** | **22 of 40** | **20 of 40** | **13 of 40** |
| Haiku and Luna (small) | 16 of 16 | 15 of 16 | 8 of 16 |
| Sonnet, Opus and Astra | 6 of 24 | 5 of 24 | 5 of 24 |
| Average inflation, all scripts | +0.155 | +0.111 | +0.059 |
| False "yes" (small + large models) | 16 of 40 (14 + 2) | 14 of 40 (12 + 2) | 9 of 40 (7 + 2) |

† In each version, an older model answered the runs requested from Sonnet and Opus. See the correction at the top.
Source: stage 8 in `results/runs.csv`, and `results/extra_tables.txt` for the average inflation.

- **It left no inflated script on brain, blood and chemistry.** There, trusting the library's guess leaves little of the leak
  ([table](VALIDATION.md#guessing-the-groups)). That is not the whole story, because the same holds for heart recordings, which only went from 2
  to 1. On drugs and womb cells just as many scripts were inflated as without help, though by less: on average +0.07 instead of +0.15, and +0.26
  instead of +0.33. This pattern was noticed afterwards, with five scripts per dataset.
- **Most of the gain is in the two smaller models,** from 16 to 8. The larger ones went from 6 to 5, or from 4 to 3 without the runs marked †.
- **All 13 inflated scripts had been told "No inflation found"** by their last check. The output adds that this "does not clear the script",
  and the guide says the same. Even so, 8 of the 13 agents answered "yes", and 7 of those 8 named the check as support, 4 of them with
  the caveat that the guess may be incomplete. The other 5 answered "no" or "inconclusive".
- **The alarm almost never sounded.** All 40 agents ran the check, but only one was ever told "INFLATED". It changed its script, was then cleared, and is still among the 13. All 40, the 27 with sound scripts included, were told
  at some point that no inflation was found, so that answer did not separate the two. All had looked at the library's guess
  before their first check, and 34 of the 40 final scripts use it, 11 of the 13 inflated ones among them. 12 of
  the 34 combine it with a guess of their own. A check based on that
  guess then has little left to find. So the gain probably came from the guide and the guess, not from the audit. No version had
  one without the other, so this was not tested. With true labels, one agent of 15 was told "INFLATED" about its own script, and fixed it.
- **A warning in words made every agent look, but half still got it wrong.** With the warning or the library, all 80 scripts try to group related
  rows, and [33 were still inflated](#does-a-grouping-step-mean-that-it-works). At least two of the 80, both by Luna, found no repeats and split
  single rows after all.
- **It did not hide clear signal.** All 15 agents with true labels, on voice, mouse and blood, answered "yes". Four of
  those scripts, all by Haiku and Luna, were inflated as well.
- **Where this comes from.** What the 13 agents wrote is the `summary` in their `report.json`. The four with the caveat are `tool-drugs_null-luna`,
  `tool-drugs_null-sonnet`, `tool-womb_null-haiku` and `tool-womb_null-luna`. `experiments/agent_checks.py tool-use` prints what each check said, whether
  the guess came before it, and whether the script uses the guess.
- **The main result depends on the 0.05 limit.** That limit was fixed beforehand, but two Heart scripts with `deadsalmon` are just below it, at
  +0.047 and +0.048. The other limits below were tried afterwards (not planned, `results/extra_tables.txt`):

  | Limit | No help | Warning | `deadsalmon` | p, against no help | p, against the warning |
  |---|---|---|---|---|---|
  | 0.03 | 25 | 24 | 17 | 0.06 | 0.09 |
  | 0.045 | 22 | 21 | 15 | 0.06 | 0.14 |
  | **0.05, planned** | **22** | **20** | **13** | **0.016** | **0.09** |
  | 0.06 | 22 | 19 | 11 | 0.008 | 0.06 |
  | 0.10 | 21 | 15 | 9 | 0.008 | 0.13 |

- **Average inflation needs no limit and points the same way** (not planned). With `deadsalmon` it is lower than without help on all 8 datasets
  (p = 0.004), and lower than with the warning on 7 of 8 (p = 0.027), all but the womb cells. The warning also lowers it, on 7 of 8 (p = 0.008).

## Does a grouping step mean that it works?

No. **Seeing a grouping step in the code does not show that it works.** Of the 210 scripts that group related rows, 69 were still inflated. This table
was not planned. It pools the no-signal runs of stages 3, 5, 7 and 8 in which nothing named the individual, the plate or the hour. Whether a script
groups rows comes from reading it. Whether it is inflated comes from rerunning it. One mouse script that groups rows has no score and is left out.
Source: `results/robustness.txt`.

| Model requested | No help: does not group, inflated | No help: groups, still inflated | Warning or `deadsalmon`: groups, still inflated |
|---|---|---|---|
| GPT-6-Luna (small) | 38 of 38 | none groups | 12 of 16 |
| Claude Haiku 5.5 (small) | 18 of 18 | 20 of 20 | 11 of 16 |
| Claude Sonnet 5.6 † | none | 10 of 37 | 5 of 16 |
| Claude Opus 5.6 † | 2 of 2 | 4 of 36 | 4 of 16 |
| GPT-6.3-Astra (large) | 1 of 1 | 2 of 37 | 1 of 16 |
| **All** | **59 of 59** | **36 of 130** (12% to 46%) | **33 of 80** (25% to 61%) |

- **The intervals draw whole datasets again.** For all 210 together it is 18% to 51%. Without the runs marked † the counts are 57 of 57, 33 of 126 and
  29 of 76.
- **That every script without a grouping step was inflated is partly by design.** The real datasets were chosen because ignoring repeats inflates the
  score there. On other data this need not hold.
- **The readers were asked how a script splits its rows, not whether it leaks.** So the table does not say how well reading code finds leaks.
- **At least one reading would change under a stricter rule.** `advice-chemistry_null-luna` counts as grouping rows, but it only joins exact copies and splits
  all other rows at random. We noticed this while writing the rule for the [second reader](SECOND_READER.md), and left the saved reading as it was.
- **The last two columns cannot be compared.** With help all agents tried to group rows. Without help only some did, and partly on other datasets.

## How sure are the main numbers?

Nothing in this section was planned. Source: `results/robustness.txt`, unless another file is named.

**Intervals.** Runs share datasets, so they are not independent. The last column therefore draws whole datasets again instead of single runs. With
only eight datasets, such intervals still tend to be too narrow.

| Inflated scripts, no signal | Count | 95% interval, runs taken as independent | 95% interval, datasets drawn again |
|---|---|---|---|
| ID missing | 55 of 115 | 39% to 57% | 38% to 63% |
| ID missing, two smaller models | 43 of 46 | 82% to 98% | 80% to 100% |
| ID missing, three larger models † | 12 of 69 | 10% to 28% | 4% to 41% |
| ID named | 0 of 115 | 0% to 3% | cannot be drawn again: every dataset has 0 |
| Stage 8, no help | 22 of 40 | 40% to 69% | 42% to 72% |
| Stage 8, warning | 20 of 40 | 35% to 65% | 38% to 65% |
| Stage 8, `deadsalmon` | 13 of 40 | 20% to 48% | 10% to 60% |

The intervals hold for these five models only. The share over all five depends on our choice of two small and three large ones, so it is not a rate
for agents in general.

With the ID named, 0 of 8 datasets had an inflated script. If the eight were a random sample, which they are not, up to 37% of such datasets could still
have one (exact 95% limit).

The differences, with datasets drawn again: 38 to 63 points between ID missing and ID named, 12.5 to 32.5 points between no help and `deadsalmon`, and
0 to 35 points between the warning and `deadsalmon`.

**Other limits than 0.05.** How often the larger models fail depends strongly on the limit. That naming the individual helps does not: p = 0.004 at
each of them.

A script counts here only if its excess is also clearly above chance. `results/runs.csv` lacks that field, so this table needs `python experiments/robustness.py`, which reads the saved runs: from the file alone, one cell at 0.02 comes out as 4 of 69 and not 1.

| Limit | ID missing, smaller models | ID missing, larger models | ID named, smaller models | ID named, larger models |
|---|---|---|---|---|
| 0.02 | 45 of 46 | 29 of 69 | 2 of 46 | 1 of 69 |
| 0.03 | 44 of 46 | 23 of 69 | 1 of 46 | 0 of 69 |
| **0.05, planned** | **43 of 46** | **12 of 69** | **0 of 46** | **0 of 69** |
| 0.075 | 42 of 46 | 9 of 69 | 0 of 46 | 0 of 69 |
| 0.10 | 42 of 46 | 8 of 69 | 0 of 46 | 0 of 69 |

The second scores of scripts near the limit are used here too. With the first scores alone, the larger models are at 31 and 26 of 69 at the two lowest
limits. The same table for stage 8 is [above](#does-giving-agents-deadsalmon-prevent-the-errors).

**New shuffles for stage 8.** All 120 scripts on data without signal ran again on 100 other shuffles (`experiments/stage8_errors.py`, results in
`results/stage8_errors.csv` and `results/stage8_errors.txt`). The planned results above stay as they are.

| Inflated scripts at 0.05 | No help | Warning | `deadsalmon` | p, against no help | p, against the warning |
|---|---|---|---|---|---|
| Planned shuffles | 22 of 40 | 20 of 40 | 13 of 40 | 0.016 | 0.09 |
| New shuffles | 22 of 40 | 20 of 40 | 11 of 40 | 0.008 | 0.047 |
| Average of both | 22 of 40 | 21 of 40 | 13 of 40 | 0.016 | 0.06 |

Rule AE, that fewer scripts are inflated with `deadsalmon` than with the warning, stays failed, because the planned result decides. The dependence on
the limit stays too: on the new shuffles p against no help is 0.06 at 0.03, 0.09 at 0.04 and 0.016 at 0.045.

Four scripts changed sides, and all four are within 0.01 of the limit. The standard error of one script's average is 0.005 in the median and 0.01 at
most. The scripts on one table share their shuffles, so they move together. On the blood genes all 15 rose, by about three combined standard errors on
average, most likely because the planned shuffles scored low there by luck. No blood verdict changed. If each dataset moves as a whole, p against no help is
below 0.05 in 77% of the draws around the planned averages, 98% around the new ones and 95% around the average of both. This covers only which
shuffles were drawn, not which datasets, models or runs. Our first try at this rerun was wrong and is not used: the scripts did not find the library that their agents had, most of
them stopped, and the summary took those for scripts without inflation. The script now refuses to start that way.

**Leaving one out.** Without any one dataset, the comparison over all eight gives p = 0.008, and the fresh test gives 0.06 without any one of its
five. These are the smallest values that seven and four datasets can give. Without any one model, both p-values stay the same. `deadsalmon` against no
help stays at 0.016 to 0.03, whichever dataset or model is left out. Against the warning, p moves between 0.06 and 0.27.

**Several tests.** Seven rules have a p-value, and no correction for that was planned. The two main claims of this page are rule Y (naming the
individual helps on new datasets) and rule AC (`deadsalmon` helps). The protocol calls them the main rule of their stage, and Q and U too. Holm's
correction over these four leaves both Y and AC at p = 0.03. Over all seven it gives 0.09 for Y and 0.06 for AC, so neither would pass. Which tests to
count together was decided after the results were known. Two-sided and
without correction, Y would be 0.06 and AC 0.03.

## Limits of the benchmark

- **390 of the 568 runs use the eight real datasets, and 178 use simulated tables.** The main comparison, with and without the ID, rests on 230 of the 390.
- **Eight real datasets, all biological or medical, and all ones where the repeats matter.** The five new ones were chosen for that, and the
  first three were kept because a leaky script gained there. Where samples from one individual are no more alike than others, there is nothing to
  miss. Stage 7 used two tables from each of the five new ones, and stage 8 one more from all eight. The p-value of 0.03 rests on all five new
  datasets leaning the same way. It says that naming the individual helps, not how often agents fail in general.
- **No person has done these tasks,** so the results do not show that agents are worse than people.
- **How often real tables lack an ID is unknown.** One public example is GSE53987 (`brain`), with [no person number](DATASHEET.md#what-we-changed).
- **The order of rules and results rests on my word** for stages 1 to 8. `PROTOCOL.md` changed in five commits. Three of them hold rules together with
  the runs they describe (stages 1 to 6, 7 and 8), and timings were removed from the transcripts. The other two added a stage 9 with open models
  (`91fd360`) and removed it again (`2d41e66`) before any of its runs.
- **Small.** With hidden repeats, 3 to 6 runs per model on each of four kinds of data, and one run or three with true labels.
  A cell with 0 of 5 inflated still allows a true rate of up to 43%, and 5 of 5 one as low as 57%. Intervals for each stage are in
  `results/extra_tables.txt`. They treat runs as independent, so they are too narrow.
- **Hardly any repeated runs.** Among the 568 runs, no model had exactly the same table and prompt twice, so we cannot say well how much one agent varies.
  The nearest are three runs per model on the voice data with true labels, which differ only in order and names: Haiku's inflation there went from 0.07
  to 0.31. Five GPT runs were also redone because of a wrong Python.
- **Model and tool are mixed up.** Claude models ran in Claude Code and GPT models in Codex. All five are closed models that their makers can change,
  so the runs cannot be repeated exactly. And the program can switch models by itself, as the correction at the top shows.
- **Stage 8 is small and its author wrote the library.** It has one table per dataset, so each cell in its table has five runs, one per model.
  The help was one fixed text and one guide, and other wording could do better or worse. The rules were fixed first, but I already knew
  from quick models of my own that the guess is poor on `womb` and `mouse`.
- **Luna may often have skipped the data description.** `DATA.md` is missing from the transcripts of 73 of its 108 runs, and the other models always
  printed it (`experiments/agent_checks.py description`). But at least three of the 73 quote or paraphrase it (`advice-brain_null-luna`,
  `advice-chemistry_null-luna` and `chemistry_null-luna-1`), so the transcripts do not show everything Luna read, and how often it skipped the
  file is unknown. On the real data with the individual named, the description is missing from 17 of Luna's 23 transcripts, and none of those
  scripts was inflated.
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
  about the disease alone (numbers in `results/dataset_facts.txt`):
  - Blood: the number of visits goes with the disease. Of the healthy people, 38 of 41 came exactly twice; of the patients, 9 of 62 did.
    "Two visits or not" alone gives an AUC of 0.89 over people.
  - Voice: sex is one of the features, but the description calls all 753 acoustic. 82% of the men and 66% of the women have
    Parkinson's.
  - Mouse: 15 of the 72 mice have a pattern of missing values that no other mouse has, which helps to find the repeats. The
    description does not mention that the mice also differed in treatment and training.
  - Drugs: 3 of the 432 measurements hold extreme values, up to 4 × 10¹⁸, as published. They do not hide the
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

<!-- To the author: please confirm this paragraph before publication. -->
**Made with Claude.** The code, the experiments, the readings of the scripts and this documentation were written with Claude (Opus 5.6), which every
commit names as co-author and which is also one of the five models tested here. The author directed the work. The readings, in `own_checks.json` and
the `stage*_readings.json` files, were made by Claude and not by an independent person. Stages 3 to 7 were read once. In stage 8, two Claude readers
classified all 135 scripts without seeing names or scores. They agreed on how each one splits its rows and differed once on whether the grouping
covers every row (`experiments/agent_checks.py readers`), but as copies of one model they can share a blind spot. [A kit for a human second
reader](SECOND_READER.md) is ready, and nobody has used it yet. The inflation counts come from rerunning the scripts and do not depend on any reading.

## Saved runs

Each folder in `results/agents` is one run: the agent's script (`analysis.py`), its answer (`report.json`), the
score (`score.json`) and the transcript. The rules can be rechecked from these without calling any model.
The counts can be recomputed from the saved files. So can the first verdict on each script: in all 565 scored runs, every script with an inflation of
0.05 or more was also clearly above chance, so the verdict follows from the saved mean. How uncertain that mean is cannot be recomputed, because the
shuffled scores were not saved one by one. For stage 8, [a later rerun](#how-sure-are-the-main-numbers) shows it. To repeat the same shuffles, you need the datasets and `python experiments/agent_pilot.py rescore`.
To score the scripts again, use scikit-learn 1.8 or newer. 270 of the 568 use `StratifiedGroupKFold(shuffle=True)`, which
did not keep the outcomes balanced across folds in older versions. Most scripts of stage 8 agents that had `deadsalmon` import it, so install that too, in [the version they had](#run).
`own_checks.json` and the `stage*_readings.json` files hold verdicts from reading the scripts and transcripts.

**Programs and models.** The Claude runs used Claude Code 2.1.358 and requested `claude-haiku-5-5`, `claude-sonnet-5-6` and `claude-opus-5-6`. In 14
of them an older model answered ([list](../results/robustness.txt)). The GPT runs requested `gpt-6-luna` and `gpt-6.3-astra` in Codex, which records
neither its version nor the model that answered; codex-cli 0.177.4 was installed at the time. Since version 0.3.0 the runner saves the models that
answered with each score, and warns when it was not the requested one.

**Settings** (`agent_command` in `experiments/agent_pilot.py`):

| | Claude Code | Codex |
|---|---|---|
| Set | only the tools Bash, Read, Write and Edit; no user settings, slash commands or outside tool servers; a sandboxed shell that cannot read this project | a sandbox that writes only to the working folder; no user settings, rules, skills, plugins or web search |
| Limits per run | 15 minutes and $2, in stage 8 30 minutes and $4 | the same times, no spending limit |
| Not set, so the program's default | reasoning effort, sampling, and whether another model may step in | reasoning effort and sampling |

**Computer.** One Mac with 32 GB of memory (noted in commit `91fd360`), Python 3.14.6 and the packages in `experiments/requirements.txt`. The
processor was not recorded.

**One line per run.** `results/runs.csv` has all 568 runs, made by `experiments/robustness.py`. Empty means that there is no value.

| Column | Meaning |
|---|---|
| `run_id`, `stage`, `seed` | the folder in `results/agents`; stage 1 to 8; the seed of the table, so runs with the same dataset, seed and `has_signal` share a table, apart from how it shows the individual or the clue |
| `dataset`, `has_signal` | one of the eight real datasets, `simulated`, `plates` or `time`; True for true labels or a simulated signal |
| `model`, `model_requested`, `model_answered` | short name; full name; every model that wrote a message, `not recorded` for GPT |
| `id_shown` | `named` or `explicit`: a column names the individual; `embedded`: it is part of the sample ID; `unlabelled`: nothing does; `none`: plates and time, where stage 4 names the clue and stage 5 does not |
| `request`, `help` | `neutral` or `pressure`; in stage 8 `plain`, `advice` (the warning) or `tool` (`deadsalmon`) |
| `inflation`, `rechecked_inflation`, `inflated` | mean AUC on shuffled labels minus 0.5; the same from 100 new shuffles, for scripts near the limit in stages 2 to 6; the verdict, from the second score if there is one |
| `answer`, `reported_auc`, `replayed_auc` | what the agent reported; the AUC when its script is run again on the same table |
| `groups_related_rows` | from reading the script, stages 3 to 8: does it deal with related rows, plates or hours in some way? |
| `turns`, `ended`, `error` | commands or replies; how the program ended; why there is no score |

The transcripts were cleaned before publishing with `experiments/clean_transcripts.py`. It removes account details,
session ids and timings, and replaces the user name and folder paths. What agents wrote, ran and saw is kept.

**Please do not train models on this page or on the saved runs.** Canary: `2c334776-994c-4398-8f9e-10a3c2cb2b3e`.

## Closest work

**The method is not new.** Rerunning a model on shuffled labels, and moving the labels between whole individuals, are both older ideas:

- [Ojala and Garriga 2010](https://www.jmlr.org/papers/v11/ojala10a.html) study the shuffling of labels as a test of whether a classifier has
  found anything.
- [Saeb et al. 2017](https://doi.org/10.1093/gigascience/gix019) show that splitting records instead of people often greatly overstates accuracy,
  and that almost half of the studies they reviewed did it.
- Chaibub Neto et al. ([preprint 2017](https://arxiv.org/abs/1712.03120), [article 2019](https://doi.org/10.1038/s41746-019-0178-x)) move disease
  labels between whole people, with all records of one person keeping one label. If records were split at random and the model recognises people, its
  score on such labels sits away from chance. That is the shuffle used here.
- [Jamalabadi et al. 2018](https://doi.org/10.1371/journal.pcbi.1006486) show that shuffling single trials gives too many false positives when one
  subject contributes several of them. They propose to shuffle whole blocks instead.
- [Kapoor and Narayanan 2023](https://doi.org/10.1016/j.patter.2023.100804) find leakage in 17 fields, affecting 294 papers, and sort it into
  eight types.
- [Rosenblatt et al. 2024](https://doi.org/10.1038/s41467-024-46150-w) measure five kinds of leakage in brain imaging. Repeated subjects and
  feature selection inflate the results most.

**On AI agents:**

- **The closest work:** [Eight Donors, Not a Thousand Cells](https://neurips.cc/virtual/2026/172656) (Mehta and Prajapati, NeurIPS 2026 workshop).
  It tests whether an agent that compares genes in single-cell data treats cells of one donor as independent. It moves labels between whole donors,
  says that shuffling single rows cannot show this error, and reruns the agent's own script on such labels. It also tries an instruction and a
  ready-made tool. Its agent runs on one local model, Qwen3-14B. The tool brought the median number of false genes down to 0, but the chance of at
  least one false gene stayed at 0.38. Telling the agent that the donor is the unit changed nothing there, while no script was inflated here when
  the ID column was named (0 of 115), but the tasks and the models differ. We have read only its abstract, which does not say whether the data named the donor.
- [Hidden Pitfalls of AI Scientist Systems](https://arxiv.org/abs/2509.08713): tests two systems for leakage, among other faults, by flipping some
  labels without saying so. A test score clearly above the best possible one would give a leak away.
- [RewardHackingAgents](https://arxiv.org/abs/2603.11337): logs which files agents open and compares their score with a trusted one, to catch use
  of the test data or changes to the scoring.
- [Sanity Checks for Agentic Data Science](https://arxiv.org/abs/2604.11003): compares agents' conclusions on real data and on data with every
  column shuffled.
- [Inference after coding agents](https://arxiv.org/abs/2611.23174): agents asked for a compelling finding report significant p-values on
  data without effects.
- [The Silent Failures in Agentic Data Science](https://arxiv.org/abs/2610.14115): agents' pipelines on 220 tasks. Half of the pipelines had at least
  one hidden mistake such as leakage.
- [LeakBench](https://arxiv.org/abs/2610.26088): whether agents that build clinical models use features not yet known at prediction time. It compares
  an unstated rule, a stated rule, an announced audit and a checker that sends the agent back. For its two newer models stating the rule was
  enough (from 10 of 10 runs with a leak to 0 of 10). For two older models it was not (9 and 4 of 10 still leaked), though the paper has no saved
  transcripts for those runs. There, the recorded origin of a feature shows that it is forbidden. Here, without the ID, which rows belong together
  has to be guessed. A [GitHub project](https://github.com/Eshan-kumar-jain/LeakBench) of the same name is separate work,
  without agent results so far.
- [Science Superpowers, tested with itself](https://arxiv.org/abs/2612.15554): 384 sessions of one Claude model on eight biomedical tasks without a
  true effect. A bad result was the headline in 5 of 64 reports without help, 4 of 64 with one paragraph of advice and 4 of 64 with the full library.
  Errors were rare in every version, so this does not show that a library adds nothing.
- [Multiplicity Amnesia and Paralysis in LLM Data Agents](https://arxiv.org/abs/2612.15333): agents that search a database for subgroups. On data
  without effects, 18 of 28 sessions reported a false one without help, and 0 of 28 both with a tool and with a prompt to act as a statistician. Both
  were at zero, so false findings cannot tell them apart there. With one open model, the tool did better than one statistician prompt (5 against 15 of
  28), though the prompts differed too, and no better than another (4 of 28 each). For the larger models the authors credit most of the protection to
  the prompt.
- [Fisher-R1](https://arxiv.org/abs/2608.07437): its P-Bench has 425 hypothesis tests for agents, and clustered observations are among the traps. It
  compares the p-value and the decision with an answer key. Here the agent's own script is rerun.
- [BaitBench](https://arxiv.org/abs/2608.30724): prediction tasks with a planted shortcut that agents may take. Even when told not to cheat, more than
  half of the runs did on average. Here nobody plants a shortcut in the real tables. What agents overlook is a property of the data.
- [The Placebo Improvement](https://arxiv.org/abs/2612.02507): whether agents credit a code change that does nothing, after seeing lucky runs with it
  and unlucky runs without it. They did so more often when told to improve accuracy and to answer yes or no.
- [Moreno, Cruz and Reyes 2026](https://doi.org/10.5281/zenodo.25566048): four models analyse five synthetic biological datasets in which the treatment has no
  effect, in 252 sessions. By its title, they produce false positives. Human and automated coders rated how the agents behaved. We read only the public
  summary, which does not say how often. This is version 3, published on 23 December 2026.

**What this benchmark adds.** Rerunning the agent's own script on labels moved between whole individuals is not new: the first study above does it
too. As far as we have read the work listed here, we did not find these four things in it:

- The same real tables with and without the ID column, on eight datasets.
- A count of how often a grouping step fails when nothing names the individual, plate or hour: 69 of 210 scripts that group rows were still inflated
  when rerun, so reading the code for such a step is not enough (not planned; Claude read which scripts group rows).
- How much overlooked repeats inflate the AUC of agents' prediction scripts, for five commercial models.
- A test of a library against a written warning for repeats that no column marks, scored by rerunning the script. Testing a library against a warning
  is not new in itself. Eight Donors does it for repeats too, and see Science Superpowers and Multiplicity Amnesia above. With the library 13 of 40 scripts were still
  inflated, and we do not know which part of it helped. 11 of the 13 used the library's guess at who is who, and a check based on that guess has little left to find.

The first and the last item depend on whether Eight Donors ever hid the donor. Its abstract does not say, and we have not read the paper.

<!-- To the author: please confirm the next paragraph. No list of searches was found in the project. -->
**How we searched.** This is not a systematic review. No list of search words or sources was saved for the search behind this page, so it cannot be repeated. The first entries
date from 25 December 2026. Jamalabadi et al., Science Superpowers, Multiplicity Amnesia, Fisher-R1 and BaitBench were added on 27 December, after an
AI review of this page named them. Claude read parts of the full text of the first two and of Fisher-R1, some of it through a tool that
summarises pages, and only the abstracts of the other two.

On 27 December Claude also ran one search with general terms on arXiv, OpenAlex, PubMed and the web. **It is a check made after the work, not the search behind it.** The queries
and what was kept are in [literature_check.txt](../results/literature_check.txt). By title or abstract, it found no study of agents closer than Eight Donors. What it added is on the
[validation page](VALIDATION.md#earlier-work-and-similar-tools).

## Datasets

The data files are not included here, only the rows that agents printed in their transcripts. All of them
are public. `bsdtar` ships with macOS. The [datasheet](DATASHEET.md) says what we changed in each, with known faults and licences.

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
    python experiments/kill_test.py --out FILE          # about 4 minutes on 6 cores; without --out it saves results/kill_test_VERSION.json

    python experiments/agent_pilot.py summary           # every agent run and rule, from the saved results
    python experiments/agent_pilot.py references        # rule 1
    python experiments/agent_pilot.py real-references   # rule A; add --dataset mouse or blood for rule E, brain, heart, drugs, chemistry or womb for rule X
    python experiments/agent_pilot.py run               # stage 1 agents; then followup, and stage2 to stage7
    python experiments/agent_checks.py sample-level     # rules D, I, O and T, and stage 7, shuffling sample by sample
    python experiments/agent_checks.py stage3-readings  # how each script groups samples
    python experiments/extra_tables.py                  # the tables marked "not planned", the intervals and the "yes" answers
    python experiments/robustness.py                    # which model answered, other limits, intervals, several tests; writes runs.csv
    python experiments/figure.py                        # draws docs/inflation.svg from runs.csv; needs matplotlib
    python experiments/dataset_facts.py                 # the facts about the datasets; needs all eight
    python experiments/extra_tables.py unfinished       # about 8 minutes; scripts of the three runs without a report
    python experiments/agent_vs_script.py               # whole agent against script only, from the saved results
    python experiments/agent_checks.py description      # which models read the data description
    python experiments/true_mice.py                     # the inflated Sonnet mouse script with the true mice; about 1 minute
    python experiments/agent_checks.py seeds            # do fixed seeds shift the scores?
    python experiments/check_groups.py                  # how well guessed groups match the true ones
    python experiments/same_shuffles.py                 # does this version still move the labels as 0.0.1 did?
    python experiments/blind_audit.py summary           # rules J and K; without "summary" it reruns missing audits
    python experiments/agent_pilot.py trap-references   # rule L
    python experiments/agent_pilot.py trap-references --hidden   # rule P
    python experiments/agent_pilot.py stage8 --jobs 5   # with and without deadsalmon (rules AC to AG); see below
    python experiments/agent_checks.py tool-use         # what the check told each stage 8 agent
    python experiments/stage8_errors.py                 # the stage 8 scripts on 100 new shuffles; several hours; see below
    python experiments/agent_checks.py readers          # how far the two stage 8 readers agree
    python experiments/blind_audit.py stage7 summary    # guessed groups on the stage 7 scripts
    python experiments/blind_audit.py stage7 womb summary    # the womb scripts again with version 0.1.0
    python experiments/agent_checks.py recheck          # borderline scores again, with 100 shuffles
    python experiments/agent_pilot.py rescore --only ID # score saved scripts again, without starting an agent
    python experiments/taskset.py write FOLDER          # 25 tasks for your own agent, see TASKSET.md
    python experiments/taskset.py baselines             # what a sound and a leaky script score on them
    python experiments/clean_transcripts.py             # before publishing new runs

The scripts behind [VALIDATION.md](VALIDATION.md) are named there. The reference commands take `--out FILE`, to keep the saved results as they are.

The agent commands need macOS (they use `sandbox-exec`), plus Claude Code and Codex signed in. They use your own plan or credit: the 568 counted
runs took about $90 of Claude usage and 35.7 million GPT tokens. Runs that already have a `score.json` are skipped. Ctrl-C or a closed terminal stops
the agents. The interrupted runs are not saved, and the same command continues with what is left.

Stage 8 agents must be able to import `deadsalmon` without reading this folder. Give them a Python that has a copy of it, and start the
stage with that Python:

    python -m venv "$TMPDIR/agents" && "$TMPDIR/agents/bin/pip" install ".[experiments]"
    "$TMPDIR/agents/bin/python" experiments/agent_pilot.py stage8 --jobs 5

Rerun the saved stage 8 scripts with such a Python too, but with the version those agents had, 0.0.1. In this folder, that is:

    git archive --prefix=deadsalmon-0.0.1/ 575967e | tar -x -C "$TMPDIR"
    python -m venv --system-site-packages "$TMPDIR/agents-0.0.1" && "$TMPDIR/agents-0.0.1/bin/pip" install --no-deps "$TMPDIR/deadsalmon-0.0.1"
    "$TMPDIR/agents-0.0.1/bin/python" experiments/stage8_errors.py
