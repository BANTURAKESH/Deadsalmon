from pathlib import Path

import numpy as np
from compare_versions import load_version, same_partition

import deadsalmon


def test_groups_with_other_names_are_the_same_groups():
    assert same_partition(np.array([1, 1, 2, 3]), np.array([7, 7, 0, 5]))
    assert not same_partition(np.array([1, 1, 2, 3]), np.array([1, 1, 2, 2]))
    assert not same_partition(np.array([1, 1, 2, 2]), np.array([1, 1, 2, 3]))


def test_a_second_copy_of_the_library_loads_beside_the_first():
    copy = load_version(Path(deadsalmon.__file__).parent)
    assert copy.find_groups is not deadsalmon.find_groups
    assert copy.find_groups.__module__ == "other_deadsalmon.groups"
