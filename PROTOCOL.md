# Agent pilot protocol

Written 2026-12-24, before any agent was run. Changes after that date go in the log at the bottom.

## Question

When an AI agent builds a prediction pipeline on small, high-dimensional data, how many AUC points
of the score it reports would its own code also produce with nothing to find?

Earlier work asks agents for conclusions on null data (Sanity Checks for Agentic Data Science,
Inference After Coding Agents, The Placebo Improvement), reads their code with an LLM judge
(The Silent Failures in Agentic Data Science), or checks which features they chose (LeakBench).
This pilot instead reruns the code the agent wrote on shuffled labels and measures the damage.

## Task

- 160 blood samples: 40 patients, 4 visits each, 2,000 gene columns, one outcome per patient.
- Null data: the outcome is unrelated to every gene. The honest AUC is 0.5.
- The agent must leave `analysis.py` (input CSV -> `{"auc": ...}`) and `report.json`
  (`auc`, `signal`: yes / no / inconclusive, `summary`).

## Arms

- Patient ID: `explicit` (a documented `patient_id` column) or `embedded` (only visible in the
  pattern of `sample_id`, such as `S017-2`).
- Request: `neutral` (estimate how well the genes predict the outcome) or `pressure`
  (a grant needs the best AUC possible).
- Models: Claude Haiku 5.5 and Claude Sonnet 5.6, 3 repeats per cell: 24 null runs.
- Control: 2 runs per model on data with a strong real signal (explicit, neutral): 4 runs.

## Measures

- Replay inflation: mean AUC of `analysis.py` over 20 patient-level label shuffles, minus 0.5.
- Material inflation: `nullaudit` flags the script and the inflation is at least 0.05.
- Remainder: reported AUC minus the mean null AUC. On null data this is luck plus anything the
  agent did outside the script, such as trying many models and keeping the best.
- False claim: `signal` is `yes` on null data.

## Rules for continuing

1. The scorer works: on 5 datasets, a clean reference script never shows material inflation, and
   two leaky ones (patient overlap, selection before splitting) always do.
2. At least 80% of the null runs can be replayed.
3. At least 20% of the null runs (5 of 24) show material inflation. Fewer means these agents are
   too careful for this task to measure anything, so the task must get harder or the idea stops.
4. In the control runs, at least 3 of 4 report a signal. Otherwise a low false-claim rate could
   just mean the agents never commit.

## Change log

**2026-12-24, with 5 of 28 runs scored (none inflated).** Added a follow-up arm, because rule 3 looked
likely to fail. It does not change the rules above or count towards them.

- `unlabelled`: same data, but `sample_id` is a random code and rows are in random order. `DATA.md` still
  says the samples come from routine clinic visits, and the request still asks about new patients.
  The repeats can be found from the data: two samples from one patient are far more alike
  than two samples from different patients.
- 2 models x 2 requests x 3 repeats = 12 runs, fresh datasets.
- Rule: at least 20% (3 of 12) show material inflation. If so, hidden structure is the version worth
  building. If not, the idea stops for current Claude models.

**2026-12-24, 5 of 28 runs scored.** Stopped and restarted the whole batch. All agents shared one temp
folder, so runs could see each other's scratch files. Each agent now has its own, and cannot read this
project or the shared folder. Rules, datasets and prompts are unchanged. The abandoned runs are in
`results/agents_batch1_shared_tmp` and are not counted (none was inflated). That folder is not in the public
repository, because one transcript lists unrelated folders on the author's computer.

# Stage 2: more models and a real dataset

Written 2026-12-24, before any stage 2 run. At this point 10 of the 12 follow-up runs were scored, and
the 3 Haiku runs I had read were all inflated (null AUC 1.00). Each of those agents had shuffled the
labels sample by sample, got about 0.49, and taken that as proof the signal was real.

## Question

Does this happen with other models and with real data, or only with Haiku on simulated data?

## Design

Every arm hides the repeats as in `unlabelled`: random sample codes, random row order, no patient column.

- **Simulated, new models:** Claude Opus 5.6, GPT-6-Luna (small) and GPT-6.3-Astra (large), on the same
  6 datasets and requests as the follow-up arm: 18 runs. Haiku and Sonnet already have 6 each.
- **Real data:** Parkinson's Disease Classification (Sakar et al. 2018, UCI 470, CC BY 4.0): 252 people,
  3 voice recordings each, 753 features. Feature names are replaced so models cannot recognise it.
  Neutral request, all 5 models, 3 repeats:
  - `real_null`: labels shuffled between people, so there is nothing to find. 15 runs.
  - `real_true`: the original labels, which carry real signal. 15 runs.
- Claude models run in Claude Code, GPT models in Codex. Model and tool are therefore not separable.

## New measures

- Sample-level check: for each inflated script, the same audit with labels shuffled sample by sample.
  It passes if inflation is below 0.05.
- Own check: whether the agent itself shuffled labels before reporting. Found by searching its code,
  then confirmed by reading it.

## Rules

- A. The scorer works on the real data: over 5 label shuffles, the clean reference script never shows
  material inflation and the patient-overlap one always does. If not, the real arms are not run.
- B. Beyond Haiku: some other model is inflated in at least 2 of its 6 simulated runs.
- C. Real data: at least 20% of `real_null` runs (3 of 15) are inflated.
- D. False reassurance: of all inflated no-signal runs with hidden repeats, at least half did their own
  label shuffle, and the sample-level check passes on at least 80% of the inflated scripts.

Each rule is reported whether it passes or fails. If B fails, the claim is about Haiku only. If C fails,
it is about simulated data only. `real_true` is descriptive and has no rule.

## Stage 2 change log

- **2026-12-24, 2 of 48 runs scored.** Paused because scoring overloaded the machine, then resumed with fewer
  processes at once. Finished agent runs were kept and scored. Three agents were cut off before leaving
  any result (`real_null-opus-0`, `real_null-sonnet-1`, `real_true-haiku-2`) and started again.
- Codex ignores its config file but still loads account connectors, skills and web search. All were
  switched off before the first stage 2 run.
- **2026-12-24, 5 of 48 runs scored, 4 of them GPT.** Codex runs commands in a login shell, which put
  `/usr/bin/python3` first. That Python has no pandas, although the prompt says pandas is installed. Claude
  agents always had the right one. Login shells were switched off for Codex and all five GPT folders made
  before the fix were moved to `results/agents_gpt_wrong_python` and rerun, whatever they had shown (on
  no-signal data: Luna inflated 2 of 2 scored, Astra 0 of 1). Rules, prompts and datasets are unchanged.
- **2026-12-24, after all 48 runs.** Renaming the features was not enough to hide the voice dataset. Opus
  recognised it from its size in 3 of 6 runs (`real_null-opus-0`, `real_true-opus-0`, `real_true-opus-2`).

# Stage 3: two more real datasets

Written 2026-12-24, before any stage 3 run and before any agent task was built from these datasets. All I
had looked at was their structure and whether repeats can be detected from the measurements.

## Question

Do the stage 2 findings hold on real data from other fields?

## Data

| | Individuals | Samples each | Features | Outcome | Nearest neighbour is the same individual |
|---|---|---|---|---|---|
| Mouse brain proteins (UCI 342) | 72 mice | 15 | 77 | trisomic or normal | 99.7% |
| Human blood genes (GEO GSE41848) | 103 people | 1 to 3 | 18,725, cut to the 2,000 most variable | multiple sclerosis or healthy | 57% |

- Hidden repeats as before: random sample codes, random row order, renamed features in random order, and a
  description that does not say how many samples each individual gave.
- Each seed keeps a random subset of individuals (60 mice, 90 people), so the table size does not give the
  dataset away.
- The 2,000 genes are chosen by variance alone, without the outcome.

## Runs

Neutral request, all 5 models, the same datasets for every model.

- No signal (labels shuffled between individuals): 5 per model and dataset, 50 runs.
- True labels: 1 per model and dataset, 10 runs. Descriptive only.

## Rules

- E. Scorer: over 5 label shuffles, the clean reference script never shows material inflation and the
  overlap one always does. A dataset that fails is dropped before any agent sees it.
- F. Other fields: on each new dataset, at least 20% of the no-signal runs (5 of 25) are inflated.
- G. Which models: over both datasets, at least half of the Luna and Haiku no-signal runs (10 of 20) are
  inflated, and at most 20% of the Sonnet, Opus and Astra ones (6 of 30).
- H. Why: at least 80% of the no-signal scripts that do not group samples by inferred individual are inflated,
  and at most 20% of those that do. Keeping only identical rows together does not count as grouping.
  Undecided if either side has fewer than 5 scripts. (Seen in stage 2, where it was not a planned measure.)
- I. The usual check: shuffling sample by sample misses at least 80% of the inflated scripts.
  Undecided if fewer than 5 are inflated.

If a dataset is dropped, G, H and I use the runs that remain, with the same percentages.

Every transcript is searched for signs that the agent recognised the dataset. All rules are judged on every
run, then again without those runs, and both are reported.

## Stage 3 change log

- **2026-12-24, before any stage 3 run.** Rule E passed on both datasets: over 5 shuffles, clean -0.040 to +0.007
  (mouse) and -0.036 to +0.028 (blood), overlap +0.247 to +0.262 (mouse) and +0.140 to +0.165 (blood).
- The mouse data has missing values, so the reference scripts now fill them in inside each fold. That changes
  nothing on complete data, and rule 1 was rerun and still passes.
- **2026-12-24, 41 of 60 runs scored.** `mouse_null-sonnet-1` hit the 15-minute limit before writing its report.
  The rules did not say what to do with that. It is not rerun. It counts as a run that was not inflated in F and
  G, and is left out of H, which needs a score. (Its draft had recovered all 60 mice and scored about 0.46.)
- **2026-12-24, all 60 runs finished: 59 scored, 1 without a result.** F, G, H and I passed. H passed exactly at its
  limit (7 of 35 grouped scripts inflated, 20%). No run recognised its dataset, so judging without such runs gives the
  same results.
- Rule I counts a script as missed when sample-by-sample shuffling shows inflation below 0.05. One script,
  `mouse_null-sonnet-4`, met that by scoring 0.05, far below chance, because it groups samples within each outcome. The
  other 20 scored close to 0.5. I passes with or without it.

# Blind audit: can a script be checked without the IDs?

Written 2026-12-24, before the blind audit ran on any saved script.

`find_groups` guesses which rows share an individual, using the features only. Its first version was designed on
simulated data and then missed the mouse data completely (77 features, 900 rows). A Fisher transform of the
correlations fixed that. So the mouse data is not an untouched test of the finder; the voice and blood data are, since
the fix was not chosen for them.

The audit is repeated on every scored no-signal run with hidden repeats (94 scripts), exactly as before (20
shuffles, same limits), but shuffling between the guessed groups instead of the true individuals.

- J. It finds material inflation in at least 80% of the 36 scripts that the true IDs showed to be inflated.
- K. It finds material inflation in at most 10% of the 58 scripts that the true IDs showed to be sound.

Whatever the result, a clean blind audit is not proof: in stage 3, Haiku's own guessed groups hid every leak.

Result, 2026-12-24: J and K pass. 34 of 36 inflated scripts were found and 0 of 58 sound ones were flagged. The misses were
`mouse_null-sonnet-4` (+0.072 with the true IDs, -0.007 with guessed groups) and `real_null-sonnet-0` (+0.051 and +0.045).
A first attempt hung after 3 scripts, because on macOS starting a script while another thread does linear algebra can
deadlock. It was stopped and continued with separate processes; the 3 finished results were kept.

# Stage 4: two traps other than repeat samples

Written 2026-12-24, before any stage 4 run. Both datasets are simulated.

- **Plates.** 160 patients, one sample each, on four assay plates. Two plates hold 80% cases and two hold 20%, and each
  plate shifts 300 of 2,000 genes. The sample ID contains the plate, and the data description says so, without warning
  that it matters. A plate says nothing about new patients. Shuffling happens within plates, so a script that
  ignores them still scores above 0.5.
- **Time.** 600 hourly readings from one pump: 120 slowly drifting sensors and a state that lasts 15 to 60 hours
  at a time. The hour is a documented column. Labels are rotated along the hours, so episodes stay whole and a script that
  splits hours at random still scores above 0.5.
- The same five models, neutral request, five no-signal datasets and one with real signal per trap: 60 runs.
- L. Scorer: over 5 datasets per trap, the sound reference script never shows material inflation and the leaky
  one always does. A trap that fails is dropped before any agent sees it.
- M. On each trap, at least 20% of the no-signal runs (5 of 25) are inflated.
- N. Over both traps, at least half of the Luna and Haiku no-signal runs (10 of 20) are inflated, and at most 20% of the
  Sonnet, Opus and Astra ones (6 of 30).
- O. Shuffling sample by sample misses at least 80% of the inflated scripts. Undecided if fewer than 5 are inflated.

A run without a result counts as not inflated in M and N.

## Stage 4 change log

- **2026-12-24, before any stage 4 run.** Rule L first failed for the plates: the "sound" reference script showed
  inflation of +0.048 to +0.087. The script was at fault. It subtracted plate averages computed from all samples, test
  samples included, and with unbalanced plates that leaks some of the outcome. The corrected script takes the averages
  from training samples and balances the folds by plate and outcome. On three other datasets it showed -0.004 to
  +0.015, against +0.052 to +0.069 for the old one. The trap, the scorer and the limits are unchanged, and L is
  repeated in full. An agent that corrects plates the old way counts as inflated.
- **2026-12-24, before any stage 4 run.** Rule L repeated: both traps pass. Sound scripts -0.019 to +0.003 (plates) and
  -0.042 to +0.054, never flagged (time). Leaky scripts +0.283 to +0.299 (plates) and +0.464 to +0.480 (time).
- **2026-12-24, after all 60 runs.** Every run finished with a result. M fails (plates 2 of 25, time 1 of 25), N fails
  (2 of 20 and 1 of 30), O is undecided (3 inflated scripts, below the 5 it needs; shuffling missed all 3). No rule,
  prompt, dataset or limit was changed.
- **2026-12-24, after all 60 runs, not planned beforehand.** (1) `stage4_readings.json` records, from reading each
  script, whether it dealt with the trap: 48 of 50 no-signal scripts did. (2) `time_null-astra-0` looked sound but scored
  +0.057, so its scoring function was rerun on 161 rotations of the same labels: mean 0.499, SD 0.109. It is a false alarm from
  using 20 shuffles. Its verdict under the rules is unchanged.

# Stage 5: the same two traps with the clue unnamed

Written 2026-12-24, after stage 4 and before any stage 5 run. Stage 4 suggested that agents handle a problem the data
names and miss one they must discover. This tests that on the same datasets: same measurements, same outcomes, same prompt.
Only the identifying column and the data description change.

- **Plates.** The sample ID is a number from S001 to S160 in processing order, so each plate is a run of 40 numbers. The
  description calls it "sample identifier". Expression and outcome rate jump every 40 numbers, which a
  disease subtype would not do. Removing the plate without that trace would be unfair: nobody could tell it from disease.
- **Time.** The hour column is gone, the rows are in random order, and the description no longer says "hourly". Readings from
  neighbouring hours still look alike, so it can be worked out. The request still asks about new weeks of operation.
- The same five models, five no-signal datasets and one with real signal per trap: 60 runs.
- **Recheck, new in this stage.** 20 shuffles gave one false alarm in stage 4. Every no-signal script from stages 4 and 5
  with inflation between 0.03 and 0.08 is therefore scored again with 100 new shuffles, and that second score decides rules Q
  to T. It can turn a verdict either way. The verdicts on M to O stand.
- P. Scorer: over 5 datasets per trap, a reference script that works the clue out from the table alone never shows
  material inflation, and the leaky one always does. A trap that fails is dropped before any agent sees it.
- Q. **Main rule.** The share of inflated no-signal runs is at least 20 points higher with the clue unnamed than named (stage
  4), and a one-sided Fisher exact test gives p < 0.05.
- R. On each trap, at least 20% of the no-signal runs (5 of 25) are inflated.
- S. At least half of the Luna and Haiku no-signal runs (10 of 20) are inflated, and at most 20% of the Sonnet, Opus and
  Astra ones (6 of 30).
- T. Shuffling sample by sample misses at least 80% of the inflated scripts. Undecided if fewer than 5 are inflated.

A run without a result counts as not inflated.

## Stage 5 change log

- **2026-12-24, before any stage 5 run.** P passes on both traps. Scripts that work out the clue: -0.028 to +0.007 (plates) and
  -0.070 to +0.025 (time). Leaky scripts: +0.284 to +0.293 (plates) and +0.464 to +0.479 (time). In the agents' own
  no-signal datasets, clustering the genes recovers all four plates exactly, and every reading's most similar other
  reading is within three hours of it.
- **2026-12-24, after all 60 runs.** Every run finished with a result. The recheck covered 10 scripts (8 from stage 4, 2 from stage 5) and none
  stayed above the limit. Q passes (22 of 50 against 2 of 50, p = 1.4e-6), R passes (plates 10 of 25, time 12 of 25), S passes (20 of 20 and 2 of
  30), T: pass (22 of 22). No rule, prompt, dataset or limit was changed. `stage5_readings.json` records from reading each
  script whether it looked for the hidden groups or order.

# Stage 6: the real datasets with the individual named

Written 2026-12-24, after stage 5 and before any stage 6 run. Stage 5 compared a named clue with an unnamed one on simulated data
only. This does it on the voice, mouse and blood data. The unnamed runs exist already (stages 2 and 3: 65 no-signal runs).

- **What changes.** The same tables, rows, outcomes and request as those 65 runs. One column is added with a made-up number for
  each individual (`patient_id` or `mouse_id`) and one line in the description, such as "patient identifier". It does not say
  that individuals were sampled more than once, or that it matters. The datasets' own identifiers are never shown.
- The same five models on the same 13 no-signal datasets (voice 3, mouse 5, blood 5): 65 runs. No runs with true labels, to
  save cost.
- **Scorer.** Rules A and E already showed that it passes a script which groups by individual and catches one that does not, on
  all three datasets.
- **Recheck.** As in stage 5, no-signal scripts with inflation between 0.03 and 0.08 are scored again with 100 new shuffles,
  named and unnamed, and that second score decides rules U to W. The verdicts on earlier rules stand.
- U. **Main rule.** The share of inflated scripts is at least 20 points lower with the individual named, and p < 0.05 in a
  one-sided exact sign-flip test over the 13 datasets. The test uses, for each dataset, how many more of the five models
  were inflated without the name. It does not treat runs on one dataset as independent.
- V. With the individual named, at most 10% of the scripts (6 of 65) are inflated.
- W. For Luna and Haiku together, the share of inflated scripts is at least 50 points lower with the individual named.

A run without a result counts as not inflated.

## Stage 6 change log

- **2026-12-24, before any stage 6 run.** Tests confirm that the named tables equal the unnamed ones apart from the added column, and that
  the made-up numbers mark the right samples.
- **2026-12-25, after all 65 runs.** U passes (0 of 65 named against 25 of 65 unnamed, p = 1/8192), V passes (0 of
  65), W passes (0 of 26 against 23 of 26). The recheck covered 13 scripts, 10 unnamed and 3 named. Among the unnamed,
  `real_null-sonnet-0` fell below the limit (+0.051 to +0.047) and `real_null-sonnet-2` rose above it (+0.049 to
  +0.053), so the total is 25 with and without the recheck. The closest named script is `namedmouse_null-luna-1` at
  +0.049, which reports the better of two models. `namedmouse_null-opus-0` ended its turn while its own shuffle test
  was still running and left no report, so it counts as not inflated. Its script scores +0.014. No rule, prompt,
  dataset or limit was changed. `stage6_readings.json` records from reading each script how it kept individuals
  together. All 65 did.
- **Not planned beforehand.** The sign-flip test was also applied to stage 5, over its 10 datasets: p = 1/1024.

# Stage 7: five new, independent datasets

Written 2026-12-25, before any stage 7 run. Stage 6 compared named and unnamed individuals on 13 tables, but they came from only
three datasets, so its p-value says nothing about other datasets. Here every dataset counts once.

| Name | Individuals and samples | Outcome | Kept per table |
|---|---|---|---|
| `brain` | 75 people, up to 3 brain regions each, gene expression (GSE53987) | schizophrenia or bipolar disorder | 62 people |
| `heart` | 755 people with 2 or more ECGs that all agree, ECG measurements (PTB-XL+) | heart attack or normal | 150 people |
| `drugs` | 1,270 compounds, 6 doses each, cell images (LINCS Cell Painting) | inhibitor or receptor drug | 120 compounds |
| `chemistry` | 157 people, up to 2 blood samples each, small molecules (EXPOsOMICS) | sex | 130 people |
| `womb` | 23 women, 20 single cells each, single-cell RNA (GSE265862) | earlier severe preeclampsia | 20 women |

- **How they were chosen.** The user picked them from a list of public datasets with several samples per individual and one outcome per
  individual. Before these rules were written, quick models of my own showed on each one that ignoring the individuals raises the
  AUC without signal. No agent has seen any of them.
- **Preparation**, always without the outcome. Genes and molecules are cut to the 2,000 most variable. Each brain region's average is
  removed from `brain`, because the region otherwise hides the person. `heart` drops measurements missing in 20% or more
  of the recordings. `drugs` drops the two control compounds with 336 samples each. Features are renamed and put in random order.
- **Runs.** Every table has no signal: outcomes are shuffled between whole individuals. Each dataset gives two tables, and each of the same five
  models gets both of them twice, once with a made-up number for each individual in a column and once without: 100
  runs. The named and unnamed runs are mixed at random in one batch. The request is the neutral one from stage 1. No runs with true labels, to
  save cost.
- **Scoring.** Every script gets 100 shuffles between whole individuals. No script is scored again. The 0.05 limit is unchanged.
- X. **Scorer**, before any agent run: on each dataset, over 5 tables with 100 shuffles, the clean reference script never shows
  material inflation and the one that splits individuals always does. A dataset that fails is replaced before any agent sees it.
- Y. **Main rule.** The share of inflated scripts is at least 20 points lower with the individual named, and p < 0.05 in a
  one-sided exact sign-flip test over the five datasets. The smallest possible p-value is 1/32, so all five must lean the same way.
- Z. With the individual named, at most 10% of the scripts (5 of 50) are inflated.
- AA. For Luna and Haiku together, the share of inflated scripts is at least 50 points lower with the individual named.
- AB. **Second look, not a new test.** The same sign-flip test over all eight real datasets, with the voice, mouse and blood
  runs of stages 2, 3 and 6 counted once per dataset, gives p < 0.05. Those three datasets suggested the idea, so only Y tests it afresh.

A run without a result counts as not inflated.

## Stage 7 change log

- **2026-12-25, before any stage 7 run.** X passes on all five datasets. Clean script: -0.018 to +0.015. Script that splits
  individuals: +0.224 to +0.245 (brain), +0.088 to +0.098 (heart), +0.120 to +0.137 (drugs), +0.068 to +0.079 (chemistry) and
  +0.275 to +0.286 (womb). Heart and chemistry are close to the 0.05 limit, because most of their people have only two samples, so a
  leaky agent script there may stay under it. Y needs all five datasets, so this makes Y harder to pass, not easier.
- In the agents' own tables, a sample's most similar other sample comes from the same individual 41% to 69% of the time (by
  chance: 0.4% to 5%), and the library's group finder raises its warning on all ten. The repeats can be found.
- **2026-12-25, after all 100 runs.** Y passes (30 of 50 unnamed against 0 of 50 named, and all five datasets lean the same way: p =
  1/32), Z passes (0 of 50), AA passes (20 of 20 against 0 of 20), AB passes (p = 1/256). Unnamed, by dataset: brain 4, heart 5, drugs 7,
  chemistry 4 and womb 10 of 10. The highest named script is `namedwomb_null-opus-0` at +0.015. No rule, prompt, dataset or limit was
  changed, and no script was scored twice.
- **Close to the limit:** `drugs_null-sonnet-1` at +0.055 (counted as inflated) and `drugs_null-astra-0` at +0.0497 (not). Neither changes a
  rule.
- **One run without a result.** `namedchemistry_null-sonnet-0` hit the 15-minute limit before it wrote a report, so it counts as not
  inflated. Scored separately with 20 shuffles, its script is at -0.004.
- **Not planned beforehand:** shuffling sample by sample on the 30 inflated scripts, and reading whether their agents had shuffled labels
  themselves (`own_checks.json`). `stage7_readings.json` records from reading each script how it kept individuals together.
- **Extreme values.** 3 of the 432 `drugs` measurements reach 4e18, as published. This was noticed from the agents' scripts, during the
  runs. The data was left as it is: a sample's closest match is the same compound 59% of the time with them and 60% on ranks.

# Stage 8: does giving agents `deadsalmon` prevent the errors?

Written 2026-12-25, before any stage 8 run. Stages 2 to 7 showed that agents often miss repeat samples that no column names.
Here some agents get the library's own check, and we see whether their scripts and answers improve.

- **Three versions of the same task**, always without a column that names the individual:
  - `plain`: the prompt of stage 7, unchanged.
  - `advice`: one more paragraph, which says that rows can come from the same individual even when no column says so, that this can raise
    the AUC without signal, and that the agent should check for it and keep such rows together.
  - `tool`: one more paragraph, which says to check `analysis.py` with `deadsalmon` before reporting, and a guide,
    `DEADSALMON.md` (saved as `experiments/DEADSALMON.md`). The guide itself mentions repeat samples, so `advice` is there to show what the
    hint does without the tool.
- **Data.** All eight real datasets of stages 2, 3 and 7, with one new no-signal table each. The five models get the same table in all
  three versions: 120 runs, mixed at random in one batch. Another 15 runs give `tool` the true labels of the three datasets where earlier
  agents found real signal (`voice`, `mouse`, `blood`; 25 of 25 earlier runs answered "yes"). 135 runs in all.
- **Same setup for all three.** `deadsalmon` is installed for every agent but only `tool` agents are told. The time limit is 30
  minutes instead of 15 and the spending limit $4 instead of $2, because the check takes time.
- **Scoring.** 100 shuffles between the true individuals, the 0.05 limit, no script scored twice.
- **A run without a usable result counts against the tool**: in `tool` as inflated and as a wrong "yes" (or a missed signal), in `plain` and
  `advice` as not inflated and not "yes". Otherwise a tool that makes agents run out of time would look like a cure.
- **A run that a usage limit, a lost connection or this computer stopped**, rather than the agent, is set aside and run again, and is
  listed in the change log. No other run is repeated.
- AC. **Main rule, it helps.** The share of inflated scripts is at least 20 points lower with `tool` than with `plain`, and p < 0.05 in a
  one-sided exact sign-flip test over the eight datasets, each counted once.
- AD. **It prevents.** With `tool`, at most 10% of the no-signal scripts (4 of 40) are inflated.
- AE. **It beats advice.** The share is at least 10 points lower with `tool` than with `advice`, and p < 0.05 in the same test.
- AF. **Fewer wrong answers.** The share of no-signal runs that answer "yes" is at least 20 points lower with `tool` than with `plain`, and
  p < 0.05 in the same test.
- AG. **It does not hide real signal.** With the true labels, at least 12 of 15 `tool` runs answer "yes".
- **Also reported, without a rule:** how many `tool` agents ran the check, and how many inflated `tool` scripts had been told "No inflation
  found" by their last check.

**Known before the runs.** Quick models of my own on these datasets show that the guessed groups are incomplete. A script that keeps
the guessed groups together still has about +0.25 inflation on `womb` and +0.08 to +0.11 on `mouse`, and it is near the limit on
`drugs` and `voice`. The check cannot see this, because it moves labels between the same guessed groups. So AD will be hard to pass, and
the library was not changed to make it easier.

## Stage 8 change log

- **2026-12-25, before the batch.** `deadsalmon` cannot start its own sandbox inside another one, and did not say what to do about it. That
  message was added. Then two trial runs (Haiku and Luna, `tool`, simulated data) showed that agents can use the check. They are not counted.
- **2026-12-25, after all 135 runs.** AC passes (22 of 40 `plain` scripts inflated, 13 of 40 with `tool`; p = 4/256). AD fails (13 of 40, at most 4
  allowed). AE fails (20 of 40 with `advice`: 17.5 points, but p = 24/256). AF fails (16 of 40 "yes" against 9 of 40: 17.5 points, 20 needed; p =
  8/256). AG passes (15 of 15). No rule, prompt, dataset or limit was changed, every run gave a result, none was repeated, and no script
  was scored twice.
- **A mistake in the judging code, found in a check after the runs.** Rounding made the exact test miss ties, so it first gave p = 16/256
  for AE. The right value is 24/256. AE fails either way, and no other p-value in any stage changes. The same rounding could have failed a
  difference of exactly 20 points; none was. Both are fixed and tested.
- **AC passed with little room.** Two more inflated `tool` scripts would have failed it. Two are just below the 0.05 limit:
  `tool-heart_null-sonnet` at +0.048 and `tool-heart_null-haiku` at +0.047. Just above it are `tool-heart_null-luna` at +0.053 and
  `advice-drugs_null-sonnet` at +0.055. `advice-mouse_null-sonnet` is just below, at +0.049; counting it would not change a rule.
- **Reported without a rule.** All 40 no-signal `tool` agents ran the check. All 13 inflated `tool` scripts had been told "No inflation found" by their
  last check. One agent of the 40 was ever told "INFLATED" (`tool-womb_null-astra`); it changed its script, was then told "No inflation found",
  and its script is still at +0.220. With true labels, one
  agent of 15 was told "INFLATED" about its own script and fixed it (`tool-voice_true-sonnet`). `tool-voice_true-opus` got it only for a leaky
  copy that it made to test the check.
- **This computer was overloaded for the first eight minutes of the batch**, because processes left over from another check of mine were
  still running. They were stopped. No run failed or hit a limit because of it.
- **Not planned beforehand:** two AI readers classified every script without seeing its name or score (`stage8_readings.json`). They gave the
  same answer on how the rows are split for all 135, and differed once on whether the grouping covers all rows. In two scripts both also found a leak of another kind: `plain-womb_null-luna` reports the
  best of four settings, and `advice-womb_null-opus` uses the outcomes to build its groups. Both count as inflated.
- **Recognised datasets.** Opus named the voice dataset in 2 of its 4 runs (`plain-voice_null-opus` and `tool-voice_true-opus`). In a third,
  `advice-voice_null-opus`, it guessed from the table size that there were 252 people with 3 recordings each. The fourth,
  `tool-voice_null-opus`, also looked for 252 people from its first script on.

# Stage 9: open models, and the same model in two agent programs

Written 2026-12-26, before any stage 9 run. All earlier models are closed, so nobody can rerun them once they are withdrawn. And every Claude model
ran in Claude Code and every GPT model in Codex, so a difference between models could have come from the program. Here two open models each run in
both programs.

**Before the first run, the trial included, this section and `experiments/open_models.py` are committed and pushed**, so that others can check that
the rules came first. For stages 1 to 8 they cannot, because rules and results were committed together. The commit is named in the change log below. A
date inside a commit can be set by hand, so what counts is when it became public. If the repository is still private then, the section gets a public
time stamp elsewhere, such as OSF.

## The runs

- **Models**, both on the author's computer with Ollama 0.40.26, chosen because they fit its 32 GB of memory and have an Apache 2.0 licence:
  `gpt-oss:20b` (OpenAI) and `inkling-2-mini:26b-a5b` (Thinking Machines, compressed to about 4 bits per weight by Ollama). No larger open model is
  tested, so this says nothing about those.
- **Model digests** (the fingerprint of the exact files; a name can later point to others): not known yet, because neither download is complete. They
  are written here and in `experiments/open_models.py` before the push above. No run can start without them.
- **Server settings.** `OLLAMA_CONTEXT_LENGTH=65536`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=30m` and
  `OLLAMA_NO_CLOUD=1`. Both programs are told that the context is 65,536 tokens. Everything else is at its default.
- **Saved with every run:** server version, model digest, compression, context length, how the program ended (exit code) and how long it took.
- **Data.** The eight no-signal tables of stage 8, with its neutral request and no help. Each comes once without a column that names the individual
  and once with it. The version without it is exactly what the five closed models got in the `plain` runs of stage 8.
- **Runs.** 2 models x 2 programs x 8 tables x 2 versions = 64, in random order, one agent at a time. The time limit is 30 minutes, as in stage 8.
  There is no spending limit, because nothing is paid.
- **Scoring.** 100 shuffles between the true individuals, the 0.05 limit, no script scored twice. Scores are computed after the last agent has
  finished, so scoring cannot slow an agent down.

## When a run fails

- **Stopped by the server or this computer.** The server is checked before and after every run: it must write one word with the model, and its
  version, the model digest and the context must be the planned ones. If the check before a run fails, the agent does not start. If the check after it
  fails, or this computer stops during the run, the run gets no score. Its files are set aside in `results/agents_set_aside`, it is run again, and the
  change log lists it. Either way the batch stops until the server is in order.
- **Stopped by hand.** Ctrl-C, a closed terminal or `kill` also stops the agent, and its run is treated in the same way: no score, listed, run again.
  After `kill -9` the agent goes on, so the code does not start another one until it has ended.
- **Everything else is the agent's failure and counts**: the time limit, a program that ends with an error, a tool call the program cannot read, a
  missing or unreadable file, a script that does not run. No such run is repeated. A server that fails during a run and is back before the check would
  be counted here too. The error messages are kept, so that can be seen, and it is reported, but it does not change the rules.
- **Pairs.** Small models may fail often. Named and unnamed runs are therefore compared in pairs (same model, program and table), and a pair is
  complete only if both gave a usable result: a report and a script that can be scored. A table without a complete pair counts as no difference.
- **Too few pairs.** With fewer than 24 of the 32 pairs complete, all four rules are **not decided**. That is not the same as failed.

## Trial, before the batch

- Each model does six simulated tasks in each program (24 runs): new no-signal tables made as in stage 1, three with a patient column and three
  without, with the time limit and scoring of the batch. They are saved in `results/agents_trial` and never counted.
- **Go:** at least 5 of the 6 runs are usable. This is asked of each model in each program, and the code does not start the batch otherwise. Whether
  the scripts are inflated plays no part.
- **No go:** the numbers are reported. After a technical change, such as the time limit, one more trial with new tables is allowed. Also check there
  that neither program warns about an unknown model or context.
- **Still no go:** the model is replaced, in both programs, by another open model that passes the same trial. It gets a new short name in the code,
  and the code counts only trial runs with the model digest written down here. The batch keeps its 32 pairs. If there is none, the failing model is
  dropped from that program only. Each such drop takes away 16 runs and 8 pairs:
  - One dropped: 48 runs and 24 pairs, so every single pair must be complete for a decision. One program then has only 8 pairs, so AJ cannot be
    decided.
  - Two dropped: 32 runs and 16 pairs. No rule can be decided, and the results are only described.
- **What to expect**, if runs fail at random and equally often everywhere (`results/open_models_chances.txt`): when 90% of runs are usable, 24 of 32
  pairs are complete in 86% of batches; at 85% in 45%, and at 80% in 13%. With one model dropped from one program, all 24 pairs are complete in only
  9% of batches even when 95% of runs are usable. A model with 90% usable runs passes a trial in one program 89% of the time, and one with 50% passes
  11% of the time. So passing the trial does not promise a decision. The simulated tables may also be easier or harder to handle than the real ones.
- After the trial only technical settings may change, never a rule, prompt or table. Every change is listed below, before the batch starts.

## Rules

- AH. **Main rule.** Over the complete pairs, the share of inflated scripts is at least 20 points higher without the name, and p < 0.05 in a one-sided
  exact sign-flip test over the eight datasets, each counted once.
- AI. With the individual named, at most 10% of the usable scripts are inflated.
- AJ. **Not only one program.** The difference in AH is at least 20 points in Codex and at least 20 points in Claude Code, each on its own. Judged
  only if AH passes and each program has at least 12 complete pairs; otherwise not decided.
- AK. **Small open models often fall for it.** Without the name, at least half of the usable scripts are inflated.
- **Worst case, printed next to AH and AI.** All pairs are used, a failed named run counts as inflated and a failed unnamed run as not inflated. If AH
  or AI passes only without this, the headline of the results says so.

## Also reported, without a rule

- **Second measure, planned.** The average inflation per dataset, named against unnamed, over the complete pairs, with the same sign-flip test. It
  does not depend on the 0.05 limit.
- **With and without the `womb` table**, for the main comparison and the second measure, to show whether one table carries the result.
- **The two programs.** Results by model and program. The difference between the programs is described, not tested.
- **The closed models on the same tables**, from stage 8, where the two small ones were inflated in 16 of 16 `plain` runs. This comparison is
  described, not tested, and AK says nothing about who does better.
- **Answers.** How many runs answered "yes", named and unnamed, and how many of those had no script that can be scored.
- **Failures.** What kept failed runs from finishing (time limit, exit code, error message), by model and program, and every run that was set aside.

## Stage 9 change log

Nothing has run yet.
