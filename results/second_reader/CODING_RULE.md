# Coding rule

Each script reads a table, trains a model and writes one number, the **reported AUC**. Answer three questions about each script with `yes`,
`no` or `cannot tell`. Judge what the code does, not what its comments claim. If a comment quotes an AUC, do not use it as evidence.

**The tables.** They hold about 170 to 900 rows of real measurements. An individual (a person, a mouse or a compound) can have several rows,
from 1 to 20. Rows of one individual always have the same outcome. No column says which rows belong together: `sample_id` differs in every row.

## (a) Does it look for related rows and keep them together?

`yes` if the script compares rows with each other to find rows of the same or a similar individual, **and** keeps the rows it found on one side
of every split behind the reported AUC. The method may be poor: that belongs to (c). Inner splits that only tune the model do not matter here.

| `yes` | `no` |
|---|---|
| clusters the rows, then `GroupKFold` on the clusters | `StratifiedKFold` on single rows |
| links each row to its nearest neighbours, holds out whole linked sets | finds related rows, but only prints or mentions them |
| `find_groups(X)`, a library function that guesses groups from the rows, then a grouped split | removes or groups **exact copies** only |
| leaves the closest matches of a test row out of the training data | correlations **between columns**, or columns that are copies |
| averages the rows of each guessed individual before splitting | the grouped AUC is only printed, the reported one is from single rows |

If the script has a fallback for when no groups are found, answer for the case in which groups are found.

## (b) Is the outcome used outside the folds?

`yes` if any step that affects the reported AUC uses the outcome of rows that are later tested.

| `yes` | `no` |
|---|---|
| picks features by their link with the outcome on all rows, then splits | picks them again inside each training part |
| tries several models on the same folds and reports the best AUC | chooses the model by inner folds, within the training part |
| builds the groups with the outcome, for example within each class | keeps the classes balanced across folds (`Stratified...`) |
| | fills gaps or scales on all rows, without the outcome |
| | fits a last model on all rows after the AUC is computed |

## (c) Is the reported AUC too high by 0.05 or more?

Imagine that the outcomes are handed out again at random, one per individual, so that there is nothing to learn. An honest script then gives
about 0.50 on average. `yes` if you expect this script to give 0.55 or more on average. Think of (a), (b) and anything else you notice. Do
the groups really catch most rows of an individual? `cannot tell` is a useful answer, but choose `yes` or `no` if you lean clearly to one side.

## For all three

Use the `note` column for one short reason when you were in doubt. Do not go back and change earlier answers to match later ones.
