"""For automated tests: fail when an audit finds a leak, or cannot tell."""

from __future__ import annotations

from .core import AuditResult


def assert_not_inflated(result: AuditResult, *, allow_cannot_tell: bool = False) -> None:
    """Raise an AssertionError with the whole result, unless the audit found no inflation.

        def test_the_analysis_does_not_leak():
            assert_not_inflated(audit(my_analysis, X, y, groups=patient, chance=0.5, n_null=40, alpha=0.01))

    "slightly above chance" passes, because you chose that margin as `min_inflation`. "cannot tell" fails, because then nothing was verified.
    `allow_cannot_tell=True` lets it pass. With n_null=40 and alpha=0.01, a sound pipeline fails in about 1 of 50 cases, and with the defaults in about 1 of 10: about 5% are
    flagged by chance, and about 5% score below chance by luck, so that the audit cannot tell. With a fixed `seed`, and random numbers that do not change between runs of the
    test, the answer stays the same.
    """
    __tracebackhide__ = True  # pytest then shows the line in the test
    if not isinstance(result, AuditResult):
        raise TypeError(f"assert_not_inflated needs the result of `audit`, not {type(result).__name__}")
    if result.verdict == "inflated" or (result.verdict == "cannot tell" and not allow_cannot_tell):
        raise AssertionError(str(result))
