"""FpsCmd making the first frame of a convergence the home reference and returning to the XML frame at its end,
against a stand-in actor, mcs, database and model."""
import pathlib
import types

import pandas as pd
import pytest

from ics.fpsActor.Commands.FpsCmd import FpsCmd

FRAME = 1234500


class Cmd:
    def __init__(self):
        self.replies = []

    def inform(self, text):
        self.replies.append(text)

    warn = inform

    def isAlive(self):
        return True


class Db:
    """mcs_home_reference holds FRAME, validated."""

    def query_dataframe(self, sql, params=None):
        if params['frameId'] != FRAME:
            return pd.DataFrame(columns=['poly_order', 'coeff_x', 'coeff_y'])
        return pd.DataFrame(dict(poly_order=[2], coeff_x=[[0.01, 0., 200., 0., 0., 0.]],
                                 coeff_y=[[0., 200., 0., 0., 0., 0.]]))


class Model:
    """Records the frame changes in `log`."""

    def __init__(self, log, *, refuses=False):
        self.log, self.refuses = log, refuses
        self.modelInfo = {pathlib.Path('/x/ALL_a.xml'): {}}

    def setHomeReference(self, transform):
        if self.refuses:
            raise ValueError('home reference refused: arm error 9.0 um')
        self.log.append('fps carried')

    def resetHomeReference(self):
        self.log.append('fps reset')


def fps(log, *, enabled=True, mcsFails=(), converge=None, refuses=False):
    """A stand-in fps: mcs fails the commands in `mcsFails`; the convergence runs `converge`."""
    def call(actor, cmdStr, **kwargs):
        log.append(f'{actor} {cmdStr}')
        return types.SimpleNamespace(didFail=cmdStr in mcsFails)

    self = types.SimpleNamespace(
        actor=types.SimpleNamespace(actorConfig=dict(moveToPfsDesign=dict(refreshHomeReference=enabled)),
                                    cmdr=types.SimpleNamespace(call=call)),
        cc=types.SimpleNamespace(calibModel=Model(log, refuses=refuses)), connectToDB=lambda cmd: Db())
    for name in ('_refreshHomeReference', 'applyHomeReference', 'resetHomeReference'):
        setattr(self, name, getattr(FpsCmd, name).__get__(self))
    self._moveToPfsDesign = converge or (lambda cmd: log.append('converge'))
    return self


def testApply():
    log = []
    assert FpsCmd.applyHomeReference(fps(log), Cmd(), FRAME)
    assert log == [f'mcs homeReference refresh frameId={FRAME}', 'fps carried']


def testMcsRefusalStaysInTheXmlFrame():
    log = []
    cmd = Cmd()
    assert not FpsCmd.applyHomeReference(fps(log, mcsFails={f'homeReference refresh frameId={FRAME}'}), cmd, FRAME)
    assert log == [f'mcs homeReference refresh frameId={FRAME}']
    assert any('XML frame' in r for r in cmd.replies)


@pytest.mark.parametrize('frameId, refuses', [(FRAME + 1, False), (FRAME, True)])
def testFpsRefusalResetsBoth(frameId, refuses):
    """A frame fps cannot read, or a transform its model refuses, returns mcs to the XML frame too."""
    log = []
    cmd = Cmd()
    assert not FpsCmd.applyHomeReference(fps(log, refuses=refuses), cmd, frameId)
    assert log == [f'mcs homeReference refresh frameId={frameId}', 'fps reset', 'mcs homeReference reset']
    assert any('XML frame' in r for r in cmd.replies)


def testResetAtTheEnd():
    log = []
    FpsCmd.moveToPfsDesign(fps(log), Cmd())
    assert log == ['converge', 'fps reset', 'mcs homeReference reset']


def testResetAfterAFailedConvergence():
    log = []

    def converge(cmd):
        raise RuntimeError('cobra lost')

    with pytest.raises(RuntimeError):
        FpsCmd.moveToPfsDesign(fps(log, converge=converge), Cmd())
    assert log[-2:] == ['fps reset', 'mcs homeReference reset']


def testDisabled():
    log = []
    FpsCmd.moveToPfsDesign(fps(log, enabled=False), Cmd())
    assert log == ['converge']
