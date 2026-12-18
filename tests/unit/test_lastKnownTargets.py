"""FpsCmd writing cobra_target before a genPfsConfigFromMcs frame, from where each cobra was last known."""
import types

import numpy as np
import pytest

from ics.fpsActor import najaVenator
from ics.fpsActor.Commands.FpsCmd import FpsCmd

CENTERS = np.array([0j, 10 + 0j, 20 + 0j, 30 + 0j])


class Cmd:
    def __init__(self):
        self.replies = []

    def warn(self, text):
        self.replies.append(text)


@pytest.fixture
def written(monkeypatch):
    """The cobra_target rows written, one table per write."""
    tables = []
    monkeypatch.setattr(najaVenator.opdb, 'OpDB', lambda: None)
    monkeypatch.setattr(najaVenator.CobraTargetTable, 'writeTargetTable',
                        lambda self: tables.append(self.dataTable))
    return tables


def fps(positions):
    cobraInfo = np.zeros(len(CENTERS), dtype=[('position', 'complex')])
    cobraInfo['position'] = positions
    cc = types.SimpleNamespace(calibModel=types.SimpleNamespace(centers=CENTERS), cobraInfo=cobraInfo,
                               nCobras=len(CENTERS), badIdx=np.array([3]))
    return types.SimpleNamespace(cc=cc)


def testLastKnownPositions(written):
    FpsCmd._writeLastKnownTargets(fps([1 + 1j, 0j, np.nan, 31 + 1j]), Cmd(), visit=12345, designId=0x5)

    [table] = written
    assert table.pfs_visit_id.tolist() == [12345] * 4
    assert table.iteration.tolist() == [0] * 4
    # known where it was last seen; unknown (zero, NaN) and bad cobras at their centre.
    assert (table.pfi_target_x_mm + 1j * table.pfi_target_y_mm).tolist() == [1 + 1j, 10, 20, 30]


def testNothingKnown(written):
    cmd = Cmd()
    FpsCmd._writeLastKnownTargets(fps(np.zeros(len(CENTERS))), cmd, visit=12345, designId=0x5)

    assert written == []
    assert cmd.replies == ['text="no cobra position known: mcs identifies this frame without targets"']


def testWrittenForTheExposedFrame():
    """The targets are written before the exposure, for the frame the exposure takes."""
    from ics.fpsActor.main import Visitor

    log = []
    actor = types.SimpleNamespace(bcast=None)
    visitor = Visitor(actor)
    actor.visitor = visitor
    cmd = types.SimpleNamespace(cmd=types.SimpleNamespace(keywords=dict(
        visit=types.SimpleNamespace(values=[12345]), designId=types.SimpleNamespace(values=[0x5]))),
        warn=lambda text: None, finish=lambda text: log.append('finish'))
    self = types.SimpleNamespace(
        actor=actor,
        _writeLastKnownTargets=lambda cmd, visit, designId: log.append(('targets', visit)),
        _exposeMcsAndUpdateAngles=lambda cmd, expTime: log.append(('expose', visitor.getNextFrameNum())),
        _buildPfsConfigFromMcs=lambda cmd, visit, designId: types.SimpleNamespace(filename='x'))

    FpsCmd.genPfsConfigFromMcs(self, cmd)

    assert log == [('targets', 12345), ('expose', 12345 * 100 + 0), 'finish']


def stepper(positions, thetas, phis):
    """A stand-in fps whose cobraCoach moves 1000 steps per radian on both arms, up to 4 rad."""
    offsets = np.tile(np.linspace(0, 4, 5), (len(CENTERS), 1))
    steps = 1000 * offsets
    model = types.SimpleNamespace(thtOffsets=offsets, phiOffsets=offsets,
                                  posThtSlowSteps=steps, negThtSlowSteps=steps,
                                  posPhiSlowSteps=steps, negPhiSlowSteps=steps)
    recorded = {}

    def setCurrentAngles(cobras, thetaAngles, phiAngles):
        recorded.update(cobras=cobras, thetas=thetaAngles, phis=phiAngles)

    cobraInfo = np.zeros(len(CENTERS), dtype=[('position', 'complex'), ('thetaAngle', 'f8'), ('phiAngle', 'f8')])
    cobraInfo['position'], cobraInfo['thetaAngle'], cobraInfo['phiAngle'] = positions, thetas, phis
    cc = types.SimpleNamespace(calibModel=model, cobraInfo=cobraInfo, allCobras=np.arange(len(CENTERS)),
                               setCurrentAngles=setCurrentAngles)
    return types.SimpleNamespace(cc=cc), recorded


def testPredictedAfterSteps():
    self, recorded = stepper([1 + 1j, 11 + 1j, 21 + 1j, 31 + 1j], thetas=[1, 1, 1, 1], phis=[1, 2, 3.9, 0.5])
    FpsCmd._recordPredictedAngles(self, np.array([0, 1, 2]), np.array([1, 1, 1]), np.array([100, -500, 300]))

    assert recorded['cobras'].tolist() == [0, 1, 2]
    np.testing.assert_allclose(recorded['thetas'], [1.001] * 3)
    # 100 steps out, 500 back, and 300 out stopped by the hard stop at 4 rad.
    np.testing.assert_allclose(recorded['phis'], [1.1, 1.5, 4.0])


def testNoPredictionWithoutPositions():
    self, recorded = stepper(np.zeros(len(CENTERS)), thetas=0, phis=0)
    FpsCmd._recordPredictedAngles(self, np.array([0, 1]), np.array([1, 1]), np.array([100, 100]))

    assert recorded == {}
