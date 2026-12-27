# Checking the readings: a kit for one person

**No person has checked the readings yet.** The benchmark says of each agent's script whether it keeps related rows together. These first
readings were made by an AI model (Claude), and models of the same family wrote some of the scripts. This kit lets one independent person read
60 of the scripts and answer the same question without seeing the first answer. The kit is ready. There are no results.

The counts of inflated scripts do not depend on the readings. They come from running the scripts again. The explanations of why scripts fail
do depend on them.

## Who can do this

- You read Python well, and you know what cross-validation and an AUC are.
- You need no knowledge of this project. It is better if you have none: please do not open its other pages or results before you finish.
- You did not work on the project.
- It takes about 3 hours: 60 scripts of about 80 lines each, 3 minutes per script. This is a guess, since nobody has done it. Take breaks.

## Steps

1. Take these from [`results/second_reader`](../results/second_reader): the folder `scripts`, `CODING_RULE.md` and `answers.csv`. Do not
   open the file whose name starts with `SAMPLING`. It says how the scripts were chosen, which could influence you.
2. Read the [coding rule](../results/second_reader/CODING_RULE.md). It is one page.
3. Read the scripts in order, from `script_01.py` to `script_60.py`. Fill in one row of `answers.csv` for each: `yes`, `no` or `cannot tell` in
   the three answer columns, and a short note if you were in doubt. You do not need to run anything.
4. Work alone. Do not ask an AI assistant about the scripts, and do not search for them. Their names were changed so that you do not know
   which model wrote them or what we found.
5. If the rule is unclear, choose the answer that fits best and write the problem in the note. Please do not ask us about a single script.

Some facts about the tables are held back, because they could influence you. You get them when you finish.

## What to send back

- `answers.csv`, with all 60 rows filled in.
- How long it took.
- Your field and your experience with Python, in one line.
- Whether you had read about this project before, whether you recognised a script, and any link you have with the project or its author.
- Whether you may be named. If not, the result is reported as "one independent reader".

## What happens then

These rules were fixed before any person read a script:

- **The result is reported whichever way it falls,** with the answers file and every disagreement.
- **The limit is a Cohen's kappa of at least 0.8 for question (a)** in the 60 scripts. Kappa is agreement beyond chance: 1 is full agreement
  and 0 is chance. "Cannot tell" counts as disagreement.
- **If kappa is below 0.8, two people read all 219 scripts again,** and the present readings are no longer used.
- Questions (b) and (c) have no limit. Question (c) compares for the first time what a careful person sees in a script with what running it shows.
- The first readings and the first answers of the person stay as they are. Disagreements are not talked away and counted as agreement.

## For whoever runs the check

    python experiments/second_reader.py make                  # writes the kit again; gives the same 60 scripts every time
    python experiments/second_reader.py score ANSWERS.csv     # kappa, agreement, the comparison with the replay, all disagreements

Send only the files named in step 1, with this page. Save the returned file under a new name in `results/second_reader`, and leave the empty
`answers.csv` as it is. `score` checks the file first and names every row that it cannot use.

## Limits of this check

- **The names are hidden, not secret.** The same scripts are public in `results/agents`, so a reader who searches can find them. No file in the
  kit links the names to the runs. `score` works the link out again.
- **The scripts are unchanged.** None names the model that wrote it. But some comments quote an AUC, and some scripts import the
  library of this project, which shows that the agent had it.
- **The sample is not a small copy of all 219 scripts.** Some kinds were drawn more often on purpose. `score` prints the plain kappa, to
  which the limit applies, and an estimate for all 219 that corrects for this.
- **It covers one group of runs only:** real data, stages 3, 7 and 8, where nothing in the table names the individual. It does not check the
  readings of stages 4 to 6 or `own_checks.json`.
- **60 scripts and one person are few.** The interval around kappa will be wide. One person can also be wrong, so a low kappa does not say who is right.
