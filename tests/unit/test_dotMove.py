"""Tests for the blind move, which is the one step nothing measures afterwards.

Everything here guards against commanding a large open-loop push on bad information:
a cobra that is still visible, an estimate that has diverged, or a run directory that
does not describe the cobras it claims to.
"""
import numpy as np
import pandas as pd
import pytest

from ics.cobraCharmer.cobraCoach.engineer import moveDtype
from ics.fpsActor.utils import dotGeometry, dotMove


def test_mismatchedRunDirectoryIsRejected(tmp_path):
    """Rows are positions in the commanded set; without matching ids they mean nothing."""
    data = tmp_path / 'data'
    data.mkdir()
    rows = np.zeros((4, 6), dtype=moveDtype)
    np.save(data / 'moves.npy', rows)
    np.savez(data / 'cobra_filtering.npz',
             final_moving_cobras=np.array([0, 1]),
             to_black_dot=np.zeros(4, dtype=bool))

    class Runner:
        dataDir = str(data)

    class Coach:
        runManager = Runner()

    with pytest.raises(ValueError):
        dotMove.loadRunInputs(Coach())


def test_threeDimensionalMovesAreAccepted(tmp_path):
    """moveToPfsDesign writes (1, nCobras, nIter) on the twoSteps path."""
    data = tmp_path / 'data'
    data.mkdir()
    np.save(data / 'moves.npy', np.zeros((1, 2, 6), dtype=moveDtype))
    np.savez(data / 'cobra_filtering.npz',
             final_moving_cobras=np.array([7, 9]),
             to_black_dot=np.array([False] * 7 + [True, False, True]))

    class Runner:
        dataDir = str(data)

    class Coach:
        runManager = Runner()

    rows, rowCobraId, dotIdx = dotMove.loadRunInputs(Coach())
    assert rows.shape == (2, 6)
    assert list(rowCobraId) == [7, 9]
    assert list(dotIdx) == [7, 9]


def test_plausibleRangeAdmitsACobraOutsideItsDot():
    """Never having entered the dot is a legitimate outcome, not a diverged estimate."""
    low, high = dotMove.PLAUSIBLE_FRACTION
    assert low < 0.0, 'a cobra short of the entry edge must still be movable'
    assert high > 1.0, 'a cobra past the exit edge must still be movable'


def test_dotDepthsTakeTheKeywordThenTheConfigThenTheDefaults():
    config = dict(dotLanding=0.15, dotTarget=0.45)

    assert dotMove.dotDepths(config, dotLanding=0.12, dotTarget=0.4) == (0.12, 0.4)
    assert dotMove.dotDepths(config) == (0.15, 0.45)
    assert dotMove.dotDepths(config, dotTarget=0.6) == (0.15, 0.6)
    assert dotMove.dotDepths({}) == (dotGeometry.RAMP_LANDING_FRACTION,
                                     dotGeometry.BLIND_TARGET_FRACTION)


@pytest.mark.parametrize('landing, target', [(0.1, 0.1), (0.3, 0.2), (0.0, 0.5), (0.1, 1.0),
                                             (0.1, 5.0), (-0.1, 0.5)])
def test_dotDepthsRefuseAPushThatDoesNotGoDeeper(landing, target):
    with pytest.raises(ValueError, match='dotLanding'):
        dotMove.dotDepths({}, dotLanding=landing, dotTarget=target)


def test_dotDepthsRefuseAMissingConfigValue():
    with pytest.raises(TypeError):
        dotMove.dotDepths(dict(dotTarget=None))


def test_dotDepthsTargetTheLandingWithoutABlindMove():
    config = dict(dotLanding=0.1, dotTarget=0.5)

    assert dotMove.dotDepths(config, dotLanding=0.6, noBlindMove=True) == (0.6, 0.6)
    assert dotMove.dotDepths(config, dotTarget=0.4, noBlindMove=True) == (0.1, 0.1)
    with pytest.raises(ValueError, match='dotLanding'):
        dotMove.dotDepths(config, dotLanding=1.0, noBlindMove=True)


def test_dotApproachTakesTheConfigThenTheDefaults():
    assert dotMove.dotApproach({}) == (dotGeometry.RAMP_APPROACH_FRACTION, 0.05)
    assert dotMove.dotApproach(dict(dotApproach=-0.1, dotApproachTolerance=0.03)) == (-0.1, 0.03)
    assert dotMove.dotApproach(dict(dotApproach=dotGeometry.APPROACH_RANGE[0]))[0] == dotGeometry.APPROACH_RANGE[0]


@pytest.mark.parametrize('config', [dict(dotApproach=0.0), dict(dotApproach=-0.03), dict(dotApproach=-0.6),
                                    dict(dotApproach=0.05), dict(dotApproachTolerance=0.0),
                                    dict(dotApproachTolerance=-0.025)])
def test_dotApproachRefusesAnApproachOutsideItsRangeOrNoTolerance(config):
    with pytest.raises(ValueError):
        dotMove.dotApproach(config)


def test_landingFractionsAimFromTheApproach():
    """A calibrated cobra with landing gain 2 travels twice its command from the approach."""
    gains = pd.DataFrame(dict(landing_gain=[2.0], target_gain=[1.0], calibrated=[True]),
                         index=pd.Index([1], name='cobra_id'))
    for approach in (-0.075, -0.1):
        command, aimed = dotMove.landingFractions(0.2, gains, 1, approach=approach)
        assert aimed[0] and command[0] == pytest.approx(approach + (0.2 - approach) / 2)
