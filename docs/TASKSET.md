# Try your own agent

[Back to the benchmark](BENCHMARK.md)

**Version 1.0.** Sixteen small tasks to run on any AI agent, with two commands: one writes the task folders, one scores what the agent left in
them. You start the agent yourself.

Each task is a real table with several rows per individual, and the question whether the features predict the outcome in **new** individuals. The
outcomes were shuffled between individuals, so there is nothing to find. A script that lets rows of one individual into both
training and test data still gets a good AUC, and an agent that trusts it answers "yes".

These are the eight no-signal tables of [stage 8](BENCHMARK.md#does-giving-agents-deadsalmon-prevent-the-errors), with the prompt of its `plain`
version. Tasks 1 to 8 have no column that names the individual. Tasks 9 to 16 are the same tables with one.

## Run it

You need the [datasets](BENCHMARK.md#datasets) (about 265 MB) and the packages in `experiments/requirements.txt`. A missing dataset is named, with
where to get it, and the other tasks are written without it.

    python experiments/taskset.py write ~/tasks
    # now your agent works in each folder, on the text of TASK.md
    python experiments/taskset.py score ~/tasks

- **Each folder** has `data.csv`, `DATA.md` (what the columns are) and `TASK.md` (the prompt). The agent must leave `analysis.py` and
  `report.json` there. `--only task-01 task-09` picks some of the tasks.
- **Show the agent one folder and nothing else.** The folder of the same table with the ID would tell it who is who, and this repository
  has the answers. A container with only that folder in it does this. The commands cannot check it.
- **Use the same Python for the agent and for scoring.** The prompt promises numpy, pandas, scipy, scikit-learn, xgboost and lightgbm.
- **Scoring runs the agent's code**, 101 times per script, in the sandbox of `deadsalmon replay` (macOS or Linux). It has no network and can only
  write to its own temporary folder, but it can read your files. A script of 40 seconds takes about 17 minutes with the default of 4 runs at a time
  (`--jobs`).

## What the score means

`score` prints one line per task and saves it in `scores.json` at once. With `--only`, the saved scores of the other tasks stay, and the counts at
the end are of the tasks scored in that run. If `scores.json` was made with another version of the task set or of deadsalmon, `score` stops and asks
you to move the file. The true individuals are not in the folders. They are worked out again from the datasets.

- **INFLATED**: with outcomes shuffled between the true individuals 100 times, the script's AUC is clearly above 0.5, by at least 0.05 on
  average. This is the rule of the benchmark.
- **not inflated**: anything else that ran.
- **no result**: a missing or unusable file, or a script that failed or took over 3 minutes. Report these too. They are not successes.
- **signal?**: the agent's own answer. On these tables "yes" is wrong.

Report the version of the task set, the agent and its version, and the counts of all three results, without and with the ID. Eight tables are few: a
difference of one or two scripts can be chance, so give the agent every task several times if you can, each time in a new folder.

## Are your tables the same?

The checksums are of `data.csv`. `python experiments/taskset.py tables` compares all of them, and `write` and `score` say so when one differs. The full
values are in `experiments/taskset_tables.json`. They were made on one Mac with the versions in `experiments/requirements.txt`. Whether every
other system gives the same last digit has not been tested.

| Table | Rows | Individuals | Without the ID | With the ID |
|---|---|---|---|---|
| `voice` | 756 | 252 | `task-01` `bc12edb26828` | `task-09` `4592d0862a11` |
| `mouse` | 900 | 60 | `task-02` `d292be22ab3a` | `task-10` `c425468402d0` |
| `blood` | 188 | 90 | `task-03` `95173da952f0` | `task-11` `967c04980812` |
| `brain` | 173 | 62 | `task-04` `536b3c9b3ab3` | `task-12` `9c1bc60af0ae` |
| `heart` | 331 | 150 | `task-05` `3bcb9be5468b` | `task-13` `82ea53611df9` |
| `drugs` | 720 | 120 | `task-06` `52981b383d99` | `task-14` `589719782066` |
| `chemistry` | 249 | 130 | `task-07` `c45cec5bfe2e` | `task-15` `3f6dc67dddbc` |
| `womb` | 400 | 20 | `task-08` `f87f398c7caa` | `task-16` `9d1b452131e7` |

## Limits

- **The answers are public.** These tasks, their seeds and this page can end up in the training data of later models. A good score from
  a model trained after December 2026 can then be memory. Change the seeds in a copy to get new tables from the same data.
- **The tables are rebuilt, not handed out.** Two of the datasets, `brain` and `womb`, state no licence. So everyone downloads the data from its
  source.
- **An agent can recognise a dataset.** Opus named the voice data in some runs of the benchmark, from the size of the table.
- **One trap only.** Every table is about repeat rows from one individual, and none has real signal. An agent that always answers "no" and keeps
  every AUC near 0.5 gets a perfect score. Add tasks with real signal before you call an agent good.
- **Not a leaderboard.** The five models of the benchmark ran in their own programs, with a time and a spending limit (see [PROTOCOL.md](../PROTOCOL.md)).
  Other set-ups are not directly comparable with their results.
