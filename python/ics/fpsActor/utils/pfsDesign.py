import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pfs.utils.pfsDesignUtils as pfsDesignUtils
from pfs.datamodel import TargetType, PfsDesign
from pfs.utils.fiberids import FiberIds
from pfs.utils.pfsDesignUtils import fakeRaDecFromPfiNominal

pfsDesignDir = '/data/pfsDesign'
from ics.fpsActor.utils.alfUtils import sgfm, dots
from ics.fpsActor.utils import dotGeometry


def readDesign(pfsDesignId):
    """Read PfsDesign from pfsDesignDir."""
    return PfsDesign.read(pfsDesignId=pfsDesignId, dirName=pfsDesignDir)


def writeDesign(pfsDesign):
    """Write PfsDesign to pfsDesignDir, do not override."""
    fullPath = os.path.join(pfsDesignDir, pfsDesign.filename)
    doWrite = not os.path.isfile(fullPath)

    if doWrite:
        pfsDesign.write(pfsDesignDir)

    return doWrite, fullPath


def createPfsDesign(calibModel, xy, moveTargetType, MOVE_MASK=None, designName='', versions=None, obstime=None):
    """Create a PfsDesign from xy positions, applying mask/targetType and faking ra/dec."""
    cobraMapping = sgfm.copy()
    MOVE_MASK = cobraMapping.COBRA_OK_MASK.to_numpy() if MOVE_MASK is None else np.asarray(MOVE_MASK, dtype=bool)

    if xy.shape[0] != len(cobraMapping) or xy.shape[1] != 2:
        raise ValueError(f'xy must have shape ({len(cobraMapping)}, 2), got {xy.shape}')

    if MOVE_MASK.shape[0] != len(cobraMapping):
        raise ValueError(f'MOVE_MASK must have length {len(cobraMapping)}, got {MOVE_MASK.shape[0]}')

    # setting positions.
    cobraMapping['x'] = xy[:, 0]
    cobraMapping['y'] = xy[:, 1]

    # setting targetType.
    cobraMapping['targetType'] = TargetType.UNASSIGNED
    cobraMapping.loc[MOVE_MASK, 'targetType'] = moveTargetType
    targetType = cobraMapping.sort_values('fiberId').targetType.to_numpy()

    # setting position to NaN where no target.
    cobraMapping.loc[~MOVE_MASK, 'x'] = np.nan
    cobraMapping.loc[~MOVE_MASK, 'y'] = np.nan

    # faking ra and dec.    
    pfiNominal = cobraMapping.sort_values('fiberId')[['x', 'y']].to_numpy()
    ra, dec = fakeRaDecFromPfiNominal(pfiNominal)

    if obstime is None:
        obstime = datetime.now(timezone.utc).isoformat()

    pfsDesign = pfsDesignUtils.makePfsDesign(pfiNominal=pfiNominal, ra=ra, dec=dec, targetType=targetType,
                                             arms='brnm', designName=designName, versions=versions, obstime=obstime)
    # Set BROKENFIBER, BROKENCOBRA, BLOCKED fiberStatus.
    pfsDesign = pfsDesignUtils.setFiberStatus(pfsDesign, calibModel=calibModel)

    return pfsDesign


def createHomeDesign(calibModel, positions, movingIdx, designName='', versions=None):
    """Create home design from current calibModel, ra and dec are faked."""
    xy = np.column_stack((np.real(positions), np.imag(positions)))
    MOVE_MASK = np.isin(sgfm.cobraId.to_numpy() - 1, movingIdx)

    return createPfsDesign(calibModel, xy, TargetType.HOME,
                           MOVE_MASK=MOVE_MASK,
                           designName=designName,
                           versions=versions)


def createBlackDotDesign(calibModel, movingIdx, designName='', versions=None, dotThetaOffset=0.0):
    """Create black dots design from current dots position, ra and dec are faked.

    With dotThetaOffset, the dots are turned that many degrees about their cobra centres
    (`dotGeometry.dotPositions`) and the design says so in its header, which is what
    moveToPfsDesign reads to converge on the same turned dots.
    """
    if dotThetaOffset:
        positions = dotGeometry.dotPositions(calibModel, thetaOffset=dotThetaOffset)
        xy = np.column_stack((positions.real, positions.imag))
    else:
        xy = np.column_stack((dots.x.to_numpy(), dots.y.to_numpy()))
    MOVE_MASK = np.isin(sgfm.cobraId.to_numpy() - 1, movingIdx)

    pfsDesign = createPfsDesign(calibModel, xy, TargetType.BLACKSPOT,
                                MOVE_MASK=MOVE_MASK,
                                designName=designName,
                                versions=versions)
    if dotThetaOffset:
        pfsDesign.header[dotGeometry.DOT_THETA_OFFSET_CARD] = (float(dotThetaOffset),
                                                               dotGeometry.DOT_THETA_OFFSET_COMMENT)
    return pfsDesign


def createDotConvergenceDesign(calibModel, pfi, allCobras, thetaAngleStart, phiAngleStart,
                               movingIdx, designName='', versions=None):
    """Create a design targeting the dot-convergence starting positions.

    thetaAngleStart and phiAngleStart are per-cobra local angles (radians) as
    returned by dotGeometry.buildSafeRamp(). Positions are computed via
    anglesToPositions and stored as BLACKSPOT targets so that moveToPfsDesign
    drives each cobra to its approach starting point before running the phi ramp.

    Parameters
    ----------
    thetaAngleStart, phiAngleStart : ndarray (nCobras,)
        Local theta and phi start angles from buildSafeRamp().
    movingIdx : ndarray
        Indices of cobras to move (good cobras).
    """
    positions = pfi.anglesToPositions(allCobras, thetaAngleStart, phiAngleStart)
    xy = np.column_stack((positions.real, positions.imag))
    MOVE_MASK = np.isin(sgfm.cobraId.to_numpy() - 1, movingIdx)

    return createPfsDesign(calibModel, xy, TargetType.BLACKSPOT,
                           MOVE_MASK=MOVE_MASK,
                           designName=designName,
                           versions=versions)


def homeMaskFromDesign(pfsDesign):
    """Return cobra mask where targetType==HOME."""
    return cobraIndexFromDesign(pfsDesign, targetType=TargetType.HOME)


def cobraIndexFromDesign(pfsDesign, targetType):
    """Return cobra mask from a given pfsDesign and targetType."""
    gfm = pd.DataFrame(FiberIds().data)
    sgfm = gfm.set_index('scienceFiberId').loc[np.arange(2394) + 1].reset_index().sort_values('cobraId')

    fiberId = pfsDesign[pfsDesign.targetType == targetType].fiberId
    cobraIds = sgfm[sgfm.fiberId.isin(fiberId)].cobraId.to_numpy()
    return cobraIds - 1
