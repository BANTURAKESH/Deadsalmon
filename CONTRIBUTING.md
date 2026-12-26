# Contributing

Bug reports are most useful with a small table, real or simulated, and the output you expected.

    pip install -e ".[test]" ruff
    python -m pytest                        # a few minutes; tests on real data skip without the datasets
    ruff check src tests experiments

- **Write the test first**, and see it fail. Test names are plain sentences.
- Keep functions small and plain. The library needs only numpy and scipy, plus pandas for `deadsalmon replay`.
- If a change needs a newer numpy, scipy or pandas, raise the version in `pyproject.toml` and in the `oldest` job of `.github/workflows/tests.yml`.
- A test that needs only the library goes on the list in `MANIFEST.in`. Those tests are in the source archive, and run with the oldest versions.
- **Do not change `PROTOCOL.md` or saved agent runs in `results/`.** They are records. A new stage adds to them.
- A change must not move the labels differently for the same seed, or the benchmark can no longer be repeated.
  `python experiments/same_shuffles.py` checks that.
- A change to a table, a prompt or the scoring of the [task set](docs/TASKSET.md) needs a new version number of its own, in `experiments/taskset.py`.
- Every number in the documentation needs a script in `experiments/` and a saved result.
- Never publish transcripts of agent runs before `experiments/clean_transcripts.py` has cleaned them. It does not touch `stderr.txt` or a leftover
  `transcript.part`: read or delete those by hand.
