# Datasheet: the tables of the benchmark and the task set

[Back to the benchmark](BENCHMARK.md) · [Try your own agent](TASKSET.md)

This page describes the data behind the [benchmark](BENCHMARK.md) and the [task set](TASKSET.md): eight public datasets that other people made, and
two kinds of simulated table. A [short section](#the-saved-agent-runs) covers the saved agent runs. The page does not hand out the data. [Datasets](BENCHMARK.md#datasets) has the links, papers, download commands and checksums.
The source pages were read on 2026-12-26, and the ethics statements in the papers on 2026-12-27.

## Why the tables were made

To test whether an analysis finds signal where there is none, when several rows come from one individual and nothing says so. The eight datasets were
chosen because ignoring the repeats inflates the score on them. They do not represent biology or medicine in general.

## What is in them

| Name | One row | One individual | Outcome 1, and 0 | In the source | Kept in a table |
|---|---|---|---|---|---|
| `voice` | a recording of a vowel | a person, 3 rows | Parkinson's disease, or healthy | 252 people, 756 rows | all |
| `mouse` | one measurement of 77 proteins | a mouse, 15 rows | Down syndrome model, or normal mouse | 72 mice, 1,080 rows | 60 mice |
| `blood` | a blood sample at a visit | a person, 1 to 3 rows | multiple sclerosis, or healthy | 103 people, 212 rows | 90 people |
| `brain` | a brain region after death | a person, 1 to 3 rows | schizophrenia or bipolar disorder, or neither | 75 people, 205 rows | 62 people |
| `heart` | an ECG | a person, 2 to 7 rows | heart attack, or normal | 755 people, 1,707 rows | 150 people |
| `drugs` | cells treated with one dose | a compound, 6 rows | inhibitor, or acts on a receptor | 1,270 compounds, 7,620 rows | 120 compounds |
| `chemistry` | a blood sample | a person, 1 or 2 rows | female, or male | 157 people, 298 rows | 130 people |
| `womb` | a single cell | a woman, 54 to 3,915 rows | earlier severe preeclampsia, or not | 23 women, 17,822 rows | 20 women, 20 cells each |

These are the rows that our loaders use (`experiments/agent_tasks.py` and `experiments/more_datasets.py`), so for `heart` and `drugs` the source has more.
In `brain`, the 0 group is 19 controls and 18 people with major depression. The simulated tables hold no data from anyone: `plate` has 160 made-up samples
on 4 lab plates, and `time` 600 made-up hourly readings of a pump (`experiments/agent_traps.py`).

## What we changed

- **Outcomes.** In the no-signal tables the outcomes are shuffled between whole individuals. The three tables with real signal keep the true ones.
- **Rows and names.** Rows and features are in random order. Features and samples have new names. The source's own identifiers are never shown:
  the version with an ID has made-up numbers. The description does not name the dataset or say that individuals were sampled more than once.
- **Features.** The outcome is never used. Genes and molecules are cut to the 2,000 most variable. `brain` has the average of each region removed.
  `heart` drops measurements that are missing in 20% or more of the recordings. `womb` has counts per 10,000 on a log scale.
- **Individuals.** `brain` has no person number in its file. We work out who is who from diagnosis, age, sex, race and two tissue
  measurements, so a mistake there is possible. `heart` keeps people whose recordings all agree. `drugs` leaves out two control compounds.

## Known faults

- **Shortcuts.** In `blood`, the number of visits gives an AUC of 0.89 without any gene. In `voice`, sex is one of the features and goes with the disease.
  So a good score on the true outcomes does not prove a disease signal. More are in the [limits](BENCHMARK.md#limits-of-the-benchmark).
- **Extreme values.** In `drugs`, 3 of the 432 features hold values up to 4 × 10¹⁸, as published.
- **Recognisable.** One model named the voice dataset from the size of its table.

## Consent, privacy and licences

We collected nothing and spoke to no one in these studies. The table says what the source pages, files and papers state. "Not found" means that we
looked and saw no statement, not that there was no approval or consent. "Not read" means that it did not open for us, or that
we did not try, as with the earlier papers that some of these refer to.

| Name | Licence | Consent and ethics | Removal of personal details |
|---|---|---|---|
| `voice` | CC BY 4.0 | not found on the [UCI page](https://doi.org/10.24432/C5MS4X); [paper](https://doi.org/10.1016/j.asoc.2018.10.022) not read | not found on the UCI page; paper not read |
| `mouse` | CC BY 4.0 | animal ethics: not found in the [paper](https://doi.org/10.1371/journal.pone.0129126), which takes its data from [an earlier one](https://doi.org/10.1371/journal.pone.0119491); that one says the animal care committee of the University of Colorado approved all procedures | no people |
| `blood` | no licence stated | not stated in the header of the file we used; [paper](https://doi.org/10.1093/hmg/ddt267) not read beyond its abstract | not stated in the header of the file we used; paper not read |
| `brain` | no licence stated | not found in the file header or the [paper](https://doi.org/10.1038/s41398-019-0492-8), which refers to an earlier paper for how the brains were obtained; that one not read | not found in either |
| `heart` | CC BY 4.0 | the PTB-XL page and [paper](https://doi.org/10.1038/s41597-020-0495-6) say an ethics committee approved publication of the anonymous data; consent not found in either | the PTB-XL page describes shifted dates, codes for names and sites, and special handling of ages over 89 |
| `drugs` | CC0 | no people: a cell line (A549) | no people |
| `chemistry` | CC BY 4.0 | not found on the Zenodo page or in the [paper](https://doi.org/10.1021/acs.est.3c03233), which refers to earlier papers for the study design; those not read | person numbers are hashed; nothing else found |
| `womb` | no licence stated | the [paper](https://doi.org/10.1038/s41591-024-03407-7) says a hospital ethics committee in Valencia approved the study and the donors gave informed consent; GEO page not read | the paper says the donors were anonymised |

- **"No licence stated" is not permission.** Ask the authors before you share those tables or anything made from them.
- **The saved transcripts contain some rows,** because agents printed them. See [the saved agent runs](#the-saved-agent-runs).
- **Do not try to find out who the people are,** and do not join these tables with other data about people.

## What to use them for

- **Good uses:** testing whether an agent, a person or a program handles repeated rows, plates and time, and testing tools that look for such mistakes.
- **No medical conclusions.** In most tables the outcomes are shuffled, and the others have shortcuts. Nothing here says who is ill, or which gene matters.
- **Not a ranking of companies or models.** Each model had few runs on each table, and the models ran in different programs.
- **Not proof that an agent is safe to use.** The tables test three mistakes. There are many others.
- **Not for training** a model that you will then test on the task set.

## The saved agent runs

`results/agents` has the 568 runs of AI agents on these tables. [Saved runs](BENCHMARK.md#saved-runs) says what is in them, how they were made and
cleaned, and what each column of `results/runs.csv` means. This is what it leaves out:

- **They contain rows of human data.** Agents printed parts of their tables, and the transcripts keep that. Some of these rows come from `blood`, `brain`
  and `womb`, which state no licence.
- **Licence.** The [MIT licence](../LICENSE) covers the scripts, answers, scores and transcripts, but not the rows of the datasets inside them. Those keep
  the terms of their source, in the table above.
- **The owner of this project decided on 2026-12-27 to publish the transcripts with those rows.** They are short pieces of tables that anyone can download
  from the source. Gene names and the IDs of people are replaced. If you made one of these datasets and want them taken out, please open an issue.
- **Corrections.** A saved run is not edited. If something about it turns out to be wrong, the pages say so with the date, and a new result gets a new
  file. An example is at the top of the [benchmark](BENCHMARK.md): another model than the requested one answered 14 runs.

## Corrections

If a source, a licence, a count or a table is wrong, or if you made one of these datasets and want a change, please open an issue in this
repository. A published table is never changed in place: a correction gets a new version of the task set, and the old checksums stay in
`experiments/taskset_tables.json`.
