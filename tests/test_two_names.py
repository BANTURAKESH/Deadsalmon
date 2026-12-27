"""One individual under two names: `audit` believes the groups it gets, but says when some of them look alike."""

import warnings
from functools import partial

import numpy as np
import pytest

from deadsalmon import audit

audit = partial(audit, chance=0.5)  # the scores here are AUCs, or stand for one

person = np.repeat(np.arange(50), 4)
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 200)) + rng.normal(size=(50, 200))[person]
y = person % 2
two_names = np.where((person < 10) & (np.arange(200) % 4 > 1), person + 50, person)


def sound(X, y):
    return rng.normal(0.5, 0.05)


def test_groups_that_look_alike_are_named_and_not_cleared():
    with pytest.warns(UserWarning, match=r"for example (\d) and 5\1\."):
        result = audit(sound, X, y, groups=two_names)
    assert result.verdict == "cannot tell" and result.alike_groups > 0.1 and "two names" in " ".join(result.reasons())


def test_complete_groups_are_cleared_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = audit(sound, X, y, groups=person)
        assert result.verdict == "no inflation found" and result.alike_groups == 0


def test_the_user_can_say_that_all_groups_are_different_individuals():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert audit(sound, X, y, groups=two_names, check_groups=False).verdict == "no inflation found"


def test_sites_do_not_make_their_individuals_look_like_one():
    site = person // 2 % 4
    from_sites = X + 3 * rng.normal(size=(4, 200))[site]
    trusted = partial(sound)
    result = audit(sound, from_sites, y, groups=person, strata=site, chance=trusted)
    assert result.alike_groups == 0 and result.design["groups_compared"]  # they were compared, and not left alone
    with pytest.warns(UserWarning, match="look like another group"):
        result = audit(sound, from_sites, y, groups=two_names, strata=site, chance=trusted)
    assert result.alike_groups > 0.1 and result.verdict == "cannot tell"


@pytest.mark.parametrize("counts", [False, True])
def test_uneven_individuals_do_not_look_like_one(counts):
    rng = np.random.default_rng(1)
    owner = np.repeat(np.arange(40), rng.integers(1, 101, 40) if counts else rng.integers(1, 8, 40))
    typical = rng.normal(size=(40, 300))[owner]
    table = rng.poisson(np.exp(rng.normal(-1.5, 1, 300) + 0.5 * typical)) if counts else 0.5 * typical + rng.normal(size=typical.shape)
    outcome = (owner % 2).astype(int)
    assert audit(sound, table, outcome, groups=owner).alike_groups == 0
    halves = np.where((owner < 10) & (np.arange(len(owner)) % 2 == 0), owner + 40, owner)
    if counts:
        clear = rng.poisson(np.exp(rng.normal(-1.5, 1, 1000) + 0.5 * rng.normal(size=(40, 1000))[owner]))
        with pytest.warns(UserWarning, match="look like another group"):
            assert audit(sound, clear, outcome, groups=halves).alike_groups > 0.1


@pytest.mark.parametrize("table", [None, {"image": X}, np.full((200, 2), "a"), X[:, :10], np.zeros((200, 30))])
def test_what_cannot_be_compared_is_left_alone(table):
    assert audit(sound, table, y, groups=person).alike_groups == 0


def test_groups_with_gaps_in_their_values_can_be_compared():
    gaps = X.copy()
    gaps[rng.random(X.shape) < 0.05] = np.nan
    with pytest.warns(UserWarning, match="look like another group"):
        assert audit(sound, gaps, y, groups=two_names).alike_groups > 0.1


def test_few_individuals_with_an_excess_are_told_to_change_their_folds():
    high = np.random.default_rng(1)
    few = audit(lambda X, y: high.normal(0.7, 0.02), X[:48], y[:48], groups=person[:48], chance=0.5)
    many = audit(lambda X, y: high.normal(0.7, 0.02), X, y, groups=person, chance=0.5)
    assert few.verdict == many.verdict == "inflated"
    assert "only 12 individuals" in " ".join(few.reasons()) and "individuals" not in " ".join(many.reasons())
