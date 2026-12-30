# Contributing

Questions and bug reports are welcome as [issues](https://github.com/BANTURAKESH/deadsalmon/issues). A bug report is most useful with a small
table, real or simulated, and the output you expected. Do not post data about real patients. For a security problem, see [SECURITY.md](SECURITY.md).

## Set up and check

    pip install -e ".[test]" ruff mypy
    python -m pytest tests/test_audit.py tests/test_limits.py tests/test_verdict.py tests/test_groups.py tests/test_robust_input.py    # under a minute
    python -m pytest                        # everything, a few minutes; tests on real data skip without the datasets
    ruff check src tests experiments
    mypy                                    # checks the types in src/deadsalmon

GitHub runs all of these on every push to `main` and every pull request, with Python 3.10, 3.12 and 3.14 on Linux, 3.13 on macOS, and once with the oldest numpy, scipy and pandas allowed.
Another job tests real AnnData, PyTorch, RDKit, zarr and Arrow objects. Here those tests are skipped unless you install the packages: `pip install "anndata>=0.13" torch rdkit h5py zarr pyarrow`.

## Rules for the library

- **Write the test first**, and see it fail. Test names are plain sentences. For a test of an exact limit, change that limit in the code for a moment
  and check that the test notices: `tests/test_limits.py` was made this way.
- Keep functions small and plain. The library needs only numpy and scipy, plus pandas for `deadsalmon replay` and scikit-learn for `trusted_cv`.
- If a change needs a newer numpy, scipy or pandas, raise the version in `pyproject.toml` and in the `oldest` job of `.github/workflows/tests.yml`.
- The first two examples of the README are also drawn in `docs/quickstart.svg` and shown in `docs/demo.ipynb`. If their output changes, run
  `python experiments/readme_figures.py`, and run and save the notebook. The tests notice if you forget.
- A test that needs only the library goes on the list in `MANIFEST.in`. Those tests are in the source archive, and run with the oldest versions.

## What is frozen, and why

- **`PROTOCOL.md` and everything already saved in `results/`.** They are records of what was planned and what happened. If one could be edited later, no
  number in the documentation could be trusted. A new stage or a new version of a result gets a new file.
- **How labels move for a given seed.** The saved benchmark scores can only be repeated with the same shuffles. `tests/test_everyday_mistakes.py` holds
  short examples that must never change. `python experiments/same_shuffles.py` checks the benchmark's own tables, and needs the datasets.
- **The tables, prompts and scoring of the [task set](docs/TASKSET.md)**, within one version. A change needs a new version number, in `experiments/taskset.py`.

## Release a version

[What a version number means](docs/API.md#what-a-version-number-means) says which changes need which number. After a release, the next change to the library starts a new version, so that one number never means two codes.

Nothing is on PyPI yet, and publishing there cannot be undone: a version number can never be used again. So this is for the owner of the project.

1. Once only: turn on private vulnerability reporting in the security settings of the repository, which `SECURITY.md` needs. On PyPI, under Publishing in your
   account, add a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) with the project name `deadsalmon`, this repository, the workflow
   `release.yml` and the environment `pypi`.
2. Set the version in `src/deadsalmon/__init__.py`, `CITATION.cff` and `CHANGELOG.md`, with the date in place of `(not released yet)`. Before the first release, also change the two
   install commands in `README.md` to `pip install deadsalmon scikit-learn` and `pip install "deadsalmon[replay]"`, and remove what it says about PyPI:
   PyPI keeps showing the README of each version as it was uploaded. The paragraph about one fixed version then names `deadsalmon==VERSION` in place of the commit.
   In `CITATION.cff`, add `date-released`, and the DOI once an archive such as Zenodo has given one. Then wait until all tests on GitHub pass.
3. Publish a release on GitHub with the tag `v` and that version, such as `v0.6.0`. `.github/workflows/release.yml` runs all tests, builds the package, tries it and puts it on PyPI.
4. After the first release, a conda package can be proposed to [conda-forge](https://conda-forge.org/docs/maintainer/adding_pkgs/), which builds from PyPI.

## Add an experiment

Every number in the documentation needs a script in `experiments/` and a saved result.

1. Write `experiments/NAME.py`. Its first lines say the question, the command and how long it takes. Fix the seeds.
2. If the result decides something, write down the limits for success before the first run, in those same lines. If you change the method after seeing a
   result, say so there.
3. Let the script save what it prints to a new file, `results/NAME.txt`. If that file is already committed, use another name, such as one with the version.
4. Name the script and the file beside each number in the documentation, and say what the result does not show.

The packages for experiments are in `experiments/requirements.txt`, with the versions that the saved runs used.

Never publish transcripts of agent runs before `experiments/clean_transcripts.py` has cleaned them. It does not touch `stderr.txt` or a leftover
`transcript.part`: read or delete those by hand.
