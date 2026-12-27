# The saved runs of the AI agents

Each folder is one of the 568 counted runs of the [benchmark](../../docs/BENCHMARK.md): the script that the agent wrote (`analysis.py`), its answer
(`report.json`, missing in three runs), the score (`score.json`), what the program printed as errors (`stderr.txt`) and the transcript
(`transcript.jsonl`). The `.json` files beside the folders hold the checks of the scorer and what was found by reading the scripts.

**AI agents wrote these scripts. Run them only in the sandbox,** with `python experiments/agent_pilot.py rescore --only ID` or `deadsalmon replay`,
never directly.

[Saved runs](../../docs/BENCHMARK.md#saved-runs) explains the files, the programs and models, and `results/runs.csv`, which has one line per run. The
transcripts contain some rows of the datasets, which keep [their own terms](../../docs/DATASHEET.md#consent-privacy-and-licences).

**Please do not train models on these files.** Canary: `2c334776-994c-4398-8f9e-10a3c2cb2b3e`.
