# Saved results

Most files have the name of the script in `experiments/` that made them. A saved result is not edited, and a new one gets a new file. Two exceptions are in
the git history: readings were added to `agents/own_checks.json`, and `open_models_chances.txt` was removed with stage 9, which never ran.

- **Which version made which file:** the [table in VALIDATION.md](../docs/VALIDATION.md#which-version-produced-what), for the checks of the library.
- **Which command made it:** the [Run section of BENCHMARK.md](../docs/BENCHMARK.md#run), for the benchmark. For the library, the sections of
  [VALIDATION.md](../docs/VALIDATION.md) name the script.
- **The runs of the AI agents:** [agents](agents/README.md), and `runs.csv` with one line per run ([columns](../docs/BENCHMARK.md#saved-runs)).
- **Not in those lists:** `check_groups.txt` and `diagnose_fixed_split.txt` (version 0.0.1), `kill_test_run1_fixed_split.json` (first run of the known
  leaks), `taskset_power.txt` (needs no version), `clean_script_scores.json`, which `agent_vs_script.py` reads,
  and `shuffle_fingerprints.json`, which `same_shuffles.py` reads.

**Superseded.** The pages quote the newer ones. Old files without a version in their name have no version line either:

| Old file | Made with | Use instead |
|---|---|---|
| `harder_cases.txt` | before 0.2.0 | `harder_cases_0.2.0.txt` |
| `many_shuffles.txt` | 0.0.1 | `many_shuffles_0.2.0.txt` |
| `compare_groups.txt`, `compare_groups_0.2.0.txt` | 0.0.1, 0.2.0 | `compare_groups_0.4.0.txt` |
| `guessed_groups_fix.txt`, `guessed_groups_fix_0.2.0.txt` | 0.0.1, 0.2.0 | `guessed_groups_fix_0.4.0.txt` |
| `repeat_detection_0.2.0.txt` | 0.2.0 | `repeat_detection_0.4.0.txt` |
| `split_ids_first_look.txt`, `split_ids.txt` | before 0.3.0 and 0.3.0 | `split_ids_0.4.0.txt` |
| `check_groups.txt` | 0.0.1 | `check_groups_0.4.0.txt` |
| `skewed_folds.txt`, `sorted_tables.txt`, `trusted_baseline.txt`, `few_individuals_baseline.txt`, `follow_the_advice.txt`, `same_shuffles_0.3.0.txt` | 0.3.0 | the same name with `_0.4.0` |
| `future_changes.txt`, `future_series.txt`, `future_few_series.txt` | 0.3.0 | the same name with `_0.4.0`. The first `future_changes.txt` still decides whether the limits were met |

`false_alarms_0.0.1.txt`, `false_alarms.txt` (0.1.0), `false_alarms_0.2.0.txt` and `false_alarms_0.4.0.txt` are all still quoted, to compare the versions. The versions in this
table come from the git history.
