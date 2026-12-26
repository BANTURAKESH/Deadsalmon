# Contributing

Bug reports are most useful with a small table, real or simulated, and the output you expected.

    pip install -e ".[test]" ruff
    python -m pytest                        # a few minutes; tests on real data skip without the datasets
    ruff check src tests experiments

- **Write the test first**, and see it fail. Test names are plain sentences.
- Keep functions small and plain. The library needs only numpy and scipy, plus pandas for `deadsalmon replay`.
- **Do not change `PROTOCOL.md` or saved agent runs in `results/`.** They are records. A new stage adds to them.
- A change must not move the labels differently for the same seed, or the benchmark can no longer be repeated.
  `python experiments/same_shuffles.py` checks that.
- Every number in the documentation needs a script in `experiments/` and a saved result.
- Never publish transcripts of agent runs before `experiments/clean_transcripts.py` has cleaned them.
