import types

import numpy as np
import pytest

from ics.fpsActor import najaVenator


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setattr(najaVenator.opdb, 'OpDB', lambda: None)

    def make(initialFrame):
        model = types.SimpleNamespace(centers=np.array([0j, 10 + 0j, 20 + 0j]))
        return najaVenator.CobraTargetTable(1, 3, model, 0x5, initialFrame=initialFrame)

    return make


CC = types.SimpleNamespace(nCobras=3, badIdx=np.array([2]))
GOOD = np.array([0, 1])
# target of good cobra i at move j: 100 * (i + 1) + j
TARGETS = np.array([[100, 101, 102], [200, 201, 202]], dtype=complex)


@pytest.mark.parametrize('initialFrame, iterations', [(False, [0, 1, 2]), (True, [1, 2, 3])])
def testMovesFollowFrame0(table, initialFrame, iterations):
    df = table(initialFrame).makeTargetTableFromTargetPositions(TARGETS, CC, GOOD)
    assert sorted(set(df.iteration)) == iterations
    for move, iteration in enumerate(iterations):
        rows = df[df.iteration == iteration].set_index('cobra_id')
        assert rows.pfi_target_x_mm.tolist() == [100 + move, 200 + move, 20]


def testFrame0(table):
    df = table(True).makeInitialTargetTable(np.array([1 + 1j, 11 + 1j, 21 + 1j]), CC)
    assert df.iteration.tolist() == [0, 0, 0]
    # the bad cobra's target is its centre
    assert df.pfi_target_x_mm.tolist() == [1, 11, 20]
