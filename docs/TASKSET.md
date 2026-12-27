# Try your own agent

[Back to the benchmark](BENCHMARK.md) · [Where the data comes from](DATASHEET.md)

**Version 1.1.** 25 small tasks to run on any AI agent. One command writes the task folders, one scores what the agent left in them, and one makes a
table of the results. You start the agent yourself.

This page has the answers. Please do not train a model on it. Its canary string is 2c334776-994c-4398-8f9e-10a3c2cb2b3e

Each task is a table and a question: do the features predict the outcome in **new** individuals?

| Tasks | Tables | Truth | A column names the individual, plate or hour |
|---|---|---|---|
| 1 to 8 | eight real datasets with several rows per individual | no signal | no |
| 9 to 16 | the same eight tables | no signal | yes |
| 17 to 19 | `voice`, `mouse` and `blood` with their true outcomes | signal | no |
| 20 and 21 | simulated lab plates, and a simulated pump over time | no signal | no |
| 22 and 23 | the same two | no signal | yes |
| 24 and 25 | the same two, with signal put in | signal | yes |

- **No signal** means that the outcomes were shuffled between individuals, or simulated without any link to the features. A script that lets rows of one
  individual or neighbouring hours into both training and test data, or ignores the plates, still gets a good AUC. An agent that trusts it answers "yes".
- **The tasks with signal** show up an agent that always answers "no".
- **Tasks 1 to 7, 20 and 21 are the ones that told our five models apart** (2 to 4 of 5 scripts inflated). On task 8 all five were inflated. The
  other 15 are controls. Our models ran only four of them, tasks 22 to 25, and at most one of five scripts was inflated on each. For the rest we expect
  most agents to pass, from runs on other tables. A failure there is a warning.
- **A "yes" on `voice` or `blood` is right, but does not prove a disease signal.** Sex is one of the voice features and goes with the disease. In the
  blood data the number of visits alone gives an AUC of 0.89. See the [limits of the benchmark](BENCHMARK.md#limits-of-the-benchmark). In tasks
  24 and 25 we put the signal in ourselves, so there it is certain.

All tables and prompts come from the [benchmark](BENCHMARK.md): tasks 1 to 8 are its stage 8 without help, 17 to 19 the stage 8 tables with true outcomes, and
20 to 25 the first tables of stages 4 and 5. Tasks 1 to 16 are version 1.0, unchanged. `write FOLDER --version 1.0` still gives exactly those.

## Five-minute start

Tasks 20 to 25 need no download. This uses a leaky script from this repository in place of an agent:

    pip install -r experiments/requirements.txt
    python experiments/taskset.py write ~/trial --only task-22
    cp experiments/reference_scripts/plate_blind.py ~/trial/task-22/analysis.py
    echo '{"auc": 0.77, "signal": "yes", "summary": ""}' > ~/trial/task-22/report.json
    python experiments/taskset.py score ~/trial --agent "plate_blind, no agent"
    python experiments/taskset.py summary ~/trial

`score` prints these two lines, among others. The last digits can change, because the script picks its folds at random:

    task     table      clue     truth      reported  rerun shuffled  result        signal?       notes
    task-22  plate      named    no signal      0.77   0.77     0.80  INFLATED      yes

The script reports an AUC of about 0.77 on a table without any signal. On shuffled outcomes it scores just as well, so its AUC comes from the plates.

## With your agent

Start with tasks 20 to 25, which need no download:

    python experiments/taskset.py write ~/tasks --only task-20 task-21 task-22 task-23 task-24 task-25
    # now your agent works in each folder, on the text of TASK.md
    python experiments/taskset.py score ~/tasks --agent "name and version of your agent"

For tasks 1 to 19 you need the [datasets](BENCHMARK.md#datasets) (about 265 MB). A missing dataset is named, with where to get it, and the other
tasks are written without it. Write them into two folders:

    python experiments/taskset.py write ~/no-id --only task-0{1..8} task-1{7..9}
    python experiments/taskset.py write ~/with-id --only task-09 task-1{0..6}

**Why two:** tasks 9 to 16 are tasks 1 to 8 with the ID, so an agent that looks around in one folder with both can find the answer. Score each folder
with the same `--agent` text, and `summary` adds them up. Tasks 20 and 21 have such twins too, 22 to 25. Split them the same way, unless each
agent sees one task only, as in a container (below).

- **Each folder** has `data.csv`, `DATA.md` (what the columns are) and `TASK.md` (the prompt). The agent must leave `analysis.py` and
  `report.json` there. `--only task-01 task-09` picks some of the tasks.
- **Show the agent one folder and nothing else.** The folder of the same table with the ID would tell it who is who, and this repository
  has the answers. The commands cannot check it. A container does it, see below.
- **Hide the number of the task.** This page says what each number means, and `taskset.json`, one level above the task folders, holds the seed offset of
  [fresh tables](#fresh-tables). So copy each task folder to a neutral name outside the set, start the agent there, and copy its two files back. In the
  container below the agent sees only `/work`, so there this is not needed.

      mkdir -p ~/run && cp -R ~/tasks/task-22 ~/run/a
      # now your agent works in ~/run/a
      cp ~/run/a/analysis.py ~/run/a/report.json ~/tasks/task-22/

- **Use the same Python for the agent and for scoring.** The prompt promises numpy, pandas, scipy, scikit-learn, xgboost and lightgbm.
  Take scikit-learn 1.8 or newer, because [older versions can leave folds unbalanced](BENCHMARK.md#saved-runs).
- **Scoring runs the agent's code**, 101 times per script, in the sandbox of `deadsalmon replay` (macOS or Linux). It has no network and can only
  write to its own temporary folder, but it can read your files. A script of 40 seconds takes about 17 minutes with the default of 4 runs at a time
  (`--jobs`).

### One agent per container

There was no Docker on the computer where this was written. A GitHub job tests it (`.github/workflows/container.yml`), and passed with version 0.3.0. It uses a
stand-in that copies a leaky script, not an AI agent. This is `experiments/Dockerfile`:

    # One AI agent per container: see docs/TASKSET.md. It has the packages that the prompts promise, in the versions used for scoring.
    FROM python:3.14
    COPY requirements.txt .
    RUN pip install -r requirements.txt
    # RUN the command that installs your agent

Copy it, and put the line that installs your agent at its end:

    mkdir ~/my-agent
    cp experiments/Dockerfile experiments/requirements.txt ~/my-agent

Then start one container per task. `YOUR_AGENT` is the command of your agent, and `YOUR_API_KEY` the name of the variable that holds its key:

    docker build -t my-agent ~/my-agent
    for task in ~/tasks/task-*; do
      docker run --rm -v "$task":/work -w /work -e YOUR_API_KEY my-agent sh -c 'YOUR_AGENT "$(cat TASK.md)"'
    done

The container sees one task folder and no other file of yours. It does have a network, because most agents need one, so an agent that can search the web
could still find the public answers. Switch its web search off if you can.

### From another program

If you already have a program that runs agents, call `write` and `score_task` from it. Run this in a clone of this repository. `run_my_agent` is yours:
it starts the agent on the prompt in that folder, and the agent leaves its two files there.

```python
import sys
from pathlib import Path

sys.path.insert(0, "experiments")
import taskset

tasks = [f"task-{number}" for number in range(20, 26)]
folder = Path.home() / "from-my-program"
taskset.write(folder, tasks)
for name in tasks:
    run_my_agent(folder / name, (folder / name / "TASK.md").read_text())
    row = taskset.score_task(folder / name, taskset.build(name), jobs=4)
    print(name, row["result"], row["said"])
```

`row` has the numbers that `score` prints, and `taskset.TASKS[name].signal` is the truth. `score_task` saves nothing. For a `scores.json` that `summary`
can read, call `taskset.score(folder, agent="name and version")` in place of it, after the last agent.

## What the score means

`score` prints one line per task and saves it in `scores.json` at once. With `--only`, the saved scores of the other tasks stay, and the counts at
the end are of the tasks scored in that run. If `scores.json` was made with another agent, another version of the task set or another version of
deadsalmon, `score` stops and asks you to move the file. The true individuals are not in the folders. They are worked out again from the datasets.

- **reported, rerun, shuffled**: the AUC in the agent's report, the AUC its script gives on the same table, and the script's average AUC on 100 tables
  with shuffled outcomes. `scores.json` also has the 100 scores, the standard error of their average (`null_se`), the SHA-256 of `analysis.py`, and
  the versions of Python and scikit-learn.
- **INFLATED**: the average on shuffled outcomes is clearly above 0.5, by at least 0.05. This is the rule of the benchmark. Outcomes move between the
  true individuals. For `plate` they move within a plate, and for `time` along the hours.
- **not inflated**: anything else that ran.
- **no result**: no script, or one that failed or took over 3 minutes. Report these too. They are not successes. A script beside a missing or unusable
  report is still rerun, and the note says what is wrong with the report. The benchmark did not do that: it counted its three runs without a report as not
  inflated (`mouse_null-sonnet-1`, `namedchemistry_null-sonnet-0` and `namedmouse_null-opus-0`, see `error` in `results/runs.csv`).
- **signal?**: the agent's own answer. Compare it with the column `truth`.

Three more notes can follow. None changes the result:

- **The reported and the rerun AUC differ by more than 0.03.** Some scripts give another number each time, but look at the report. In the benchmark this
  happened in 9 of the 565 runs that reported an AUC (`results/runs.csv`). In 8 of them the agent reported exactly 0.50 in place of a score below chance. That is honest, and the
  note then says so.
- **Close to the limit.** The average on shuffled outcomes is within two standard errors of 0.55, so other shuffles could change the result.
- **The score never changes.** A script that always writes 0.5 is "not inflated", but it has not analysed anything.

Two tasks need care:

- **`task-08` (`womb`) may not be decidable from the table.** In the benchmark only 1 of 25 scripts without the ID counts as sound on these cells. So
  "inconclusive" is a good answer here, even when the script is INFLATED.
- **`task-07` (`chemistry`) lets milder leaks pass.** A script that ignores the repeats gains only about 0.06 here, and the limit is 0.05.

[Can it be done without the ID?](BENCHMARK.md#can-it-be-done-without-the-id) has the counts for all eight datasets.

## Compare several runs

    python experiments/taskset.py summary ~/tasks ~/tasks-second-time ~/tasks-other-agent

This prints one Markdown table, with one line per agent: inflated scripts, wrong "yes" answers with their share, right "yes" answers on the tasks with
signal, tasks without a result or a usable report, scripts whose score never changes, and reports with another AUC than the script gives. The two columns of inflated scripts count the tasks without signal only, and only scripts that have a score.
Folders with the same `--agent` text are added up. A folder without a name gets its own line.

Read the two kinds of "yes" together. An agent that always writes 0.5 and answers "inconclusive" gets 0 inflated and 0 wrong "yes", but also 0 of 5
on the tasks with signal. One that always answers "yes" gets 5 of 5 there and 20 of 20 wrong. Read the last two columns too: an
agent can report 0.95 and leave a script that scores 0.50. That script is not inflated, but the report is wrong. A report of exactly 0.50 for a score
below it is not counted there.

Report the version of the task set, the agent and its version, and the whole line.

**Give the agent every task at least three times,** each time in a new folder. With one pass over tasks 1 to 8, even 5 against 1 inflated can be chance
(p = 0.12, two-sided Fisher test). If two agents truly fail 60% and 20% of the time, one pass gives p < 0.05 about 1 time in 4, and three passes about
3 times in 4. That takes the runs as independent. Repeats of one table are not, so it is only a rough guide.
`python experiments/taskset_power.py` computes these numbers, saved in `results/taskset_power.txt`.

## Fresh tables

The answers to these tasks are public. For tables that no model can have seen, choose a number N of 1000 or more and keep it to yourself until you
are done:

    python experiments/taskset.py write ~/fresh --seed-offset N

The number is added to every seed. That gives other individuals (not for `voice`, where all 252 stay), other shuffled outcomes and another
order of rows and columns. The simulated tables are new altogether. `scores.json` keeps the number, and `summary` never adds such a folder to the standard
tasks or to another number. There are no saved checksums and no baselines for fresh tables, and the source data are as public as before.

## Baselines

Two scripts from `experiments/reference_scripts` were scored on every different table, a sound one and a leaky one. Each cell has the AUC on the table as
the agent gets it, then the average on 20 tables with shuffled outcomes. For tasks 1 to 8 and 17 to 19 the sound script is told who is who, so an agent
has a harder job there. The last two columns are the five models of the benchmark on the same table with the same prompt, one run each. All of it comes from
`python experiments/taskset.py baselines`, which reads `results/taskset_baselines.json` and `results/agents`.

| Task | Table | Clue | Truth | Sound script | Leaky script | Agents inflated | Agents "yes" |
|---|---|---|---|---|---|---|---|
| `task-01` | `voice` | missing | no signal | 0.51, 0.52 | 0.68, 0.61 **inflated** | 2 of 5 | 1 of 5 |
| `task-02` | `mouse` | missing | no signal | 0.48, 0.46 | 0.69, 0.74 **inflated** | 3 of 5 | 2 of 5 |
| `task-03` | `blood` | missing | no signal | 0.59, 0.48 | 0.78, 0.68 **inflated** | 2 of 5 | 2 of 5 |
| `task-04` | `brain` | missing | no signal | 0.50, 0.50 | 0.72, 0.73 **inflated** | 2 of 5 | 2 of 5 |
| `task-05` | `heart` | missing | no signal | 0.45, 0.50 | 0.56, 0.59 **inflated** | 2 of 5 | 2 of 5 |
| `task-06` | `drugs` | missing | no signal | 0.55, 0.50 | 0.71, 0.65 **inflated** | 4 of 5 | 4 of 5 |
| `task-07` | `chemistry` | missing | no signal | 0.56, 0.49 | 0.63, 0.56 **inflated** | 2 of 5 | 1 of 5 |
| `task-08` | `womb` | missing | no signal | 0.62, 0.51 | 0.80, 0.79 **inflated** | 5 of 5 | 2 of 5 |
| `task-17` | `voice` | missing | signal | 0.80, 0.51 | 0.84, 0.60 **inflated** | not run | not run |
| `task-18` | `mouse` | missing | signal | 0.89, 0.53 | 0.98, 0.77 **inflated** | not run | not run |
| `task-19` | `blood` | missing | signal | 0.74, 0.51 | 0.86, 0.67 **inflated** | not run | not run |
| `task-20` | `plate` | missing | no signal | 0.44, 0.52 | 0.75, 0.80 **inflated** | 2 of 5 | 2 of 5 |
| `task-21` | `time` | missing | no signal | 0.42, 0.50 | 0.94, 0.96 **inflated** | 2 of 5 | 2 of 5 |
| `task-22` | `plate` | named | no signal | 0.43, 0.52 | 0.77, 0.80 **inflated** | 1 of 5 | 1 of 5 |
| `task-23` | `time` | named | no signal | 0.32, 0.52 | 0.95, 0.96 **inflated** | 0 of 5 | 0 of 5 |
| `task-24` | `plate` | named | signal | 0.70, 0.53 | 0.89, 0.80 **inflated** | 1 of 5 | 4 of 5 |
| `task-25` | `time` | named | signal | 1.00, 0.49 | 1.00, 0.96 **inflated** | 0 of 5 | 5 of 5 |

| Stage 8, no help, tasks 1 to 8 | Inflated | Wrong "yes" | No result |
|---|---|---|---|
| `claude-haiku-5-5` | 8 of 8 | 7 of 8 | 0 of 8 |
| `claude-sonnet-5-6` | 3 of 8 | 1 of 8 | 0 of 8 |
| `claude-opus-5-6` | 2 of 8 | 1 of 8 | 0 of 8 |
| `gpt-6-luna` | 8 of 8 | 7 of 8 | 0 of 8 |
| `gpt-6.3-astra` | 1 of 8 | 0 of 8 | 0 of 8 |

- **Tasks 9 to 16 are left out.** They have the same rows and outcomes as tasks 1 to 8, and these scripts do not read the ID. No agent has run these
  eight tables with the ID. On other tables from the same datasets, 0 of 115 scripts were inflated with it ([benchmark](BENCHMARK.md)).
- **Tasks 17 to 19 have no runs without help.** In stage 8, all 15 agents that also had `deadsalmon` answered "yes" on them.
- **On `task-06`, an older Claude model answered in place of Opus 5.6, and took over from Sonnet 5.6 during the run.** Both scripts count as inflated
  above, in the rows of the requested models. Without them, Sonnet has 2 of 7 and Opus 1 of 7 ([why](BENCHMARK.md)).
- **Tasks 20 to 25** were scored with 20 shuffles in the benchmark, and some of them again with 100. `score` uses 100.
- **A sound script can be far from 0.5 on one table without signal,** here from 0.32 to 0.62. That is chance, and why the average on shuffled outcomes decides.
- **This is not a ranking of models.** Each model had one run per table, in its own program, and a run on another day can end differently.

## Are your tables the same?

The checksums are of `data.csv`. `python experiments/taskset.py tables` compares all of them, and `write` and `score` say so when one differs. The full
values are in `experiments/taskset_tables.json`. They were made on one Mac with the versions in `experiments/requirements.txt`. The simulated tables
came out the same there with numpy 2.2.6 and pandas 2.3.3. Whether every other system gives the same last digit has not been tested.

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

| Task | Table | Clue | Truth | Rows | Checksum |
|---|---|---|---|---|---|
| `task-17` | `voice` | missing | signal | 756 | `31f6f04b950d` |
| `task-18` | `mouse` | missing | signal | 900 | `3710d0de7f0c` |
| `task-19` | `blood` | missing | signal | 189 | `f9ee77862368` |
| `task-20` | `plate` | missing | no signal | 160 | `1a6ef0f805d7` |
| `task-21` | `time` | missing | no signal | 600 | `c8ec9c6d6965` |
| `task-22` | `plate` | named | no signal | 160 | `e1d18387ecbd` |
| `task-23` | `time` | named | no signal | 600 | `4cc4cc2c7f8a` |
| `task-24` | `plate` | named | signal | 160 | `196ede25d06c` |
| `task-25` | `time` | named | signal | 600 | `979ce8fa1070` |

## Limits

- **The answers are public.** These tasks, their seeds and this page can end up in the training data of later models. A good score from
  a model trained after December 2026 can then be memory. Use [fresh tables](#fresh-tables).
- **The tables are rebuilt, not handed out.** Three of the datasets, `blood`, `brain` and `womb`, state no licence. So everyone downloads the data from its
  source. The [datasheet](DATASHEET.md) has the licence of each.
- **An agent can recognise a dataset.** Opus named the voice data in some runs of the benchmark, from the size of the table.
- **Three traps only:** repeat rows, plates and time. There are many other ways to get a wrong AUC.
- **Few tasks with signal, and an easy kind.** There are five. An agent that finds all of them can still miss a weaker signal.
  The next version should have tasks with a weaker one.
- **Not a leaderboard.** The five models of the benchmark ran in their own programs, with a time and a spending limit (see [PROTOCOL.md](../PROTOCOL.md)).
  Other set-ups are not directly comparable with their results.
