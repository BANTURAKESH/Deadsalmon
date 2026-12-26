# deadsalmon

`deadsalmon` checks whether a prediction script gets a good score when there is nothing to find. It reruns the whole script on
your data with shuffled outcomes. A sound script then has an AUC of about 0.5 on average. If it stays clearly above 0.5, part of its AUC
on the real outcomes is made by the script itself.

    deadsalmon replay analysis.py data.csv --infer-groups --no-sandbox

- `--infer-groups` guesses from the measurements which rows come from the same individual, and moves their outcomes together. Use
  it when no column says so. If a column does, use `--groups COLUMN` instead. Shuffling rows one by one would hide this kind of leak.
- `--no-sandbox` is needed because your shell already runs in a sandbox, and a second one cannot start inside it.
- It runs the script 21 times, 4 at a time (`--jobs`). Allow a few minutes.

**INFLATED** means that the script finds signal where there is none. The usual cause is that rows from one individual are in both the
training and the test data. Selecting features or tuning on all rows does it too.

**No inflation found** does not prove that the script is sound, because the guess can be incomplete.

To see the guess, or to use it in your script:

```python
from deadsalmon import find_groups

guess = find_groups(X)  # X: the measurements, without the outcome
guess.groups            # one group number per row
guess.linked            # share of rows that look like a repeat of another row
```

If your script keeps the guessed groups together, checking it with `--infer-groups` uses the same guess twice. It cannot then
show leaks between rows that the guess missed.
