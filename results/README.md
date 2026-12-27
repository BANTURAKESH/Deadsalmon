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

**Superseded.** These older files have no version line. The pages quote the newer ones:

| Old file | Made with | Use instead |
|---|---|---|
| `harder_cases.txt` | before 0.2.0 | `harder_cases_0.2.0.txt` |
| `many_shuffles.txt` | 0.0.1 | `many_shuffles_0.2.0.txt` |
| `compare_groups.txt` | 0.0.1 | `compare_groups_0.2.0.txt` |
| `guessed_groups_fix.txt` | 0.0.1 | `guessed_groups_fix_0.2.0.txt` (only the womb cells differ) |

`false_alarms_0.0.1.txt`, `false_alarms.txt` (0.1.0) and `false_alarms_0.2.0.txt` are all still quoted, to compare the versions. The versions in this
table come from the git history.
