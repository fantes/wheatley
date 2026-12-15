"""JSSP instances in Taillard form load as PSP Problems (see ADR 0001)."""

from pathlib import Path

import numpy as np
import pytest

from psp.utils.loaders import PSPLoader
from psp.utils.taillard_rcpsp import TaillardRcpsp

CPAIOR_DIRS = sorted(Path("instances/jssp").glob("*/*x*"))


def as_ints(nested):
    return [[int(v) for v in mode] for mode in nested]


@pytest.mark.parametrize("directory", CPAIOR_DIRS, ids=str)
def test_cpaior_instances_load(directory):
    instance = sorted(directory.glob("*.npz"))[0]
    n_jobs, n_machines = map(int, directory.name.split("x"))

    problem = PSPLoader(verbose=False).load_single(str(instance))

    # One mode per JSSP task, plus the source and the sink.
    assert problem.n_modes == n_jobs * n_machines + 2
    assert problem.n_resources == n_machines
    mode, dmin, dmax = (np.array(as_ints(d)) for d in problem.durations)
    assert (dmin <= mode).all() and (mode <= dmax).all()
    assert problem.stochastic == (directory.parent.name == "stochastic")


def test_uncertain_durations_are_kept():
    instance = "instances/jssp/stochastic/10x10/10x10_0.npz"
    with np.load(instance) as raw:
        real_min_max_mode = raw["durations"][0, 0]

    problem = TaillardRcpsp.from_file(instance)

    # Job 1 is the source; job 2 is the first JSSP task.
    mode, dmin, dmax = (problem.durations[i][1][0] for i in range(3))
    assert (mode, dmin, dmax) == tuple(real_min_max_mode[[3, 1, 2]])


def test_npz_matches_converted_sm():
    loader = PSPLoader(verbose=False)
    npz = loader.load_single("instances/jssp/deterministic/10x10/10x10_0.npz")
    sm = loader.load_single("instances/psp/taillards/10x10/10x10_0.sm")

    assert [as_ints(d) for d in npz.durations] == [as_ints(d) for d in sm.durations]
    assert [sorted(map(int, s)) for s in npz.successors] == [
        sorted(map(int, s)) for s in sm.successors
    ]
    assert [[list(map(int, m)) for m in r] for r in npz.resource_cons] == [
        [list(map(int, m)) for m in r] for r in sm.resource_cons
    ]


def test_taillard_text_file():
    problem = TaillardRcpsp.from_file("instances/taillard/ta01.txt")
    assert problem.n_modes == 15 * 15 + 2
    assert not problem.stochastic


def test_sparse_taillard_is_rejected():
    with pytest.raises(ValueError, match="sparse"):
        TaillardRcpsp.from_file("instances/taillard/ta01_sparse.txt")
