"""fps doBlindMove: the push of a noBlindMove convergence, run as its own command."""
import types

import numpy as np
import pytest

from ics.fpsActor.Commands import FpsCmd as fpsCmdModule
from ics.fpsActor.Commands.FpsCmd import FpsCmd

CONFIG = dict(convergence=dict(dotLanding=0.1, dotTarget=0.5))


class Cmd:
    def __init__(self, **keywords):
        self.replies = []
        self.cmd = types.SimpleNamespace(keywords={k: types.SimpleNamespace(values=[v])
                                                   for k, v in keywords.items()})

    def inform(self, text):
        self.replies.append(('i', text))

    def finish(self, text=''):
        self.replies.append((':', text))

    def fail(self, text):
        self.replies.append(('f', text))

    def warn(self, text):
        self.replies.append(('w', text))


class Tracker:
    lastPush = None


@pytest.fixture
def pushes(monkeypatch):
    """The blindMoveToDots calls, each as its keyword arguments."""
    calls = []

    def blindMoveToDots(cc, tracker, dotGlobalIdx, **kwargs):
        calls.append(kwargs)
        tracker.lastPush = np.arange(len(dotGlobalIdx))
        return len(dotGlobalIdx)

    monkeypatch.setattr(fpsCmdModule.dotMove, 'blindMoveToDots', blindMoveToDots)
    return calls


@pytest.fixture
def fps():
    """An fps left at the landing of a noBlindMove convergence."""
    cmdSet = object.__new__(FpsCmd)
    cmdSet.actor = types.SimpleNamespace(actorConfig=CONFIG, dotOverride={}, cc=object())
    cmdSet.dotTracker = Tracker()
    cmdSet.dotCobras = np.array([3, 7, 11])
    cmdSet.dotRun = dict(landingFraction=0.1, dotThetaOffset=0.0)
    cmdSet.dotPushPending = True
    return cmdSet


def test_thePushAimsAtTheConfiguredTarget(fps, pushes):
    cmd = Cmd()
    fps.doBlindMove(cmd)
    assert cmd.replies[-1] == (':', 'text="doBlindMove: 3/3 dot cobras pushed to dotTarget=0.5"')
    assert pushes == [dict(cmd=cmd, targetFraction=0.5, requireHidden=True, dotThetaOffset=0.0)]


def test_theKeywordTargetTakesPrecedence(fps, pushes):
    fps.doBlindMove(Cmd(dotTarget=0.6))
    assert pushes[0]['targetFraction'] == 0.6


def test_theOverrideTargetTakesPrecedenceOverTheConfig(fps, pushes):
    fps.actor.dotOverride = dict(dotTarget=0.4)
    fps.doBlindMove(Cmd())
    assert pushes[0]['targetFraction'] == 0.4


def test_aTargetNotDeeperThanTheLandingIsRefusedAndTheLandingKept(fps, pushes):
    cmd = Cmd(dotTarget=0.1)
    fps.doBlindMove(cmd)
    assert cmd.replies[-1][0] == 'f' and not pushes and fps.dotPushPending


def test_turnedDotsPushEveryDotCobra(fps, pushes):
    fps.dotRun['dotThetaOffset'] = 30.0
    fps.doBlindMove(Cmd())
    assert pushes[0]['requireHidden'] is False and pushes[0]['dotThetaOffset'] == 30.0


def test_aLandingIsPushedOnce(fps, pushes):
    fps.doBlindMove(Cmd())
    cmd = Cmd()
    fps.doBlindMove(cmd)
    assert cmd.replies[-1][0] == 'f' and len(pushes) == 1


@pytest.mark.parametrize('state', [dict(dotPushPending=False), dict(dotRun=None)])
def test_withoutALandingNothingIsPushed(fps, pushes, state):
    for name, value in state.items():
        setattr(fps, name, value)
    cmd = Cmd()
    fps.doBlindMove(cmd)
    assert cmd.replies[-1][0] == 'f' and not pushes


def test_withoutATrackerNothingIsSizedAndTheLandingIsReleased(fps, pushes):
    fps.dotTracker = None
    assert fps._doBlindMove(Cmd(), 0.5) is None
    assert not pushes and not fps.dotPushPending


def test_theConvergenceTargetIsKept(fps, pushes):
    """A dotTarget given to the noBlindMove convergence is the push's, unless doBlindMove names one."""
    fps.dotRun['dotTarget'] = 0.7
    fps.doBlindMove(Cmd())
    assert pushes[0]['targetFraction'] == 0.7
    fps.dotPushPending = True
    fps.doBlindMove(Cmd(dotTarget=0.6))
    assert pushes[1]['targetFraction'] == 0.6
