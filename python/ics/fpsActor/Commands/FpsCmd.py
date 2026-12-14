import logging
import os
import pathlib
import signal
import subprocess as sub
import sys
import time
from importlib import reload

import cv2
import ics.cobraCharmer.pfiDesign as pfiDesign
import ics.fpsActor.boresightMeasurements as boresightMeasure
import ics.fpsActor.utils.pfsConfig as pfsConfigUtils
import ics.fpsActor.utils.pfsDesign as pfsDesignUtils
import ics.utils.sps.fits as fits
import numpy as np
import opscore.protocols.keys as keys
import opscore.protocols.types as types
import pandas as pd
from ics.cobraCharmer import pfi as pfiControl
from ics.cobraCharmer.cobraCoach import calculation
from ics.cobraCharmer.cobraCoach import cobraCoach
from ics.cobraCharmer.cobraCoach import engineer as eng
from ics.cobraCharmer import homeReference as homeRef
from ics.cobraCharmer import plateTransform as plateTf
from ics.fpsActor import fpsFunction as fpstool
from ics.fpsActor import fpsState
from ics.fpsActor import najaVenator
from ics.fpsActor.utils import blindMoveCalib
from ics.fpsActor.utils import display as vis
from ics.fpsActor.utils import dotGeometry
from ics.fpsActor.utils import dotMove
from ics.fpsActor.utils import motorScales
from ics.cobraCharmer import targetValidation
from pfs.utils.database import opdb
from pfs.utils import butler
from pfs.utils.pfsConfigUtils import tweakTargetPosition
from pfs.utils.versions import collectVersions
import ics.utils.cmd as cmdUtils
from pfs.datamodel import TargetType

# actorConfig['plateTransform'] overrides these, plus any of ics.cobraCharmer.plateTransform.FIT_KEYS
PLATE_DEFAULTS = dict(record=True, apply=False, anchors=(), critical=())

reload(vis)

reload(calculation)
reload(pfiControl)
reload(cobraCoach)
reload(najaVenator)
reload(eng)

reload(pfsConfigUtils)



class FpsCmd(object):
    def __init__(self, actor):
        # This lets us access the rest of the actor.
        self.actor = actor

        self.nv = najaVenator.NajaVenator()

        self.tranMatrix = None
        # Position estimate for the dot cobras, carried from the convergence through
        # every blind move that follows it.  None when no dot convergence has run, which
        # is also what says no flux scan can be stepped.
        self.dotTracker = None
        self.dotCobras = None
        # The conditions of the last dot convergence, as dotMove.blindMoveRecords takes them.
        self.dotRun = None
        # Declare the commands we implement. When the actor is started
        # these are registered with the parser, which will call the
        # associated methods when matched. The callbacks will be
        # passed a single argument, the parsed and typed command.
        #
        self.vocab = [
            ('ping', '', self.ping),
            ('status', '', self.status),
            ('reset', '[<mask>]', self.reset),
            ('power', '[<mask>]', self.power),
            ('powerOn', '', self.powerOn),
            ('powerOff', '', self.powerOff),
            ('diag', '', self.diag),
            ('calib', '[<board>] [@updateModel] [@ccw]', self.calib),
            ('hk', '[<board>] [@short]', self.hk),
            ('writeModel', '<xml>', self.writeModel),
            ('connect', '', self.connect),
            ('fpgaSim', '@(on|off) [<datapath>]', self.fpgaSim),
            ('ledlight', '@(on|off)', self.ledlight),
            ('loadDesign', '<id>', self.loadDesign),
            ('loadModel', '[<xml>]', self.loadModel),
            ('cobraAndDotRecenter', '', self.cobraAndDotRecenter),
            ('movePhiForThetaOps', '<runDir>', self.movePhiForThetaOps),
            ('movePhiForDots', '<angle> <iteration> [<visit>]', self.movePhiForDots),
            ('movePhiToAngle', '<angle> <iteration> [<visit>]', self.movePhiToAngle),
            ('createHomeDesign', '[@(phi|theta|all)] [<maskFile>] [<designName>]', self.createHomeDesign),
            ('createBlackDotDesign', '[<maskFile>] [<designName>] [<dotThetaOffset>]',
             self.createBlackDotDesign),
            ('createDotConvergenceDesign', '[<maskFile>] [<designName>]', self.createDotConvergenceDesign),
            ('createThetaPhiScanDesign', '<thetaAngle> <phiAngle> [<designName>]', self.createThetaPhiScanDesign),
            ('genPfsConfigFromMcs', '<visit> <designId> [<expTime>]', self.genPfsConfigFromMcs),
            ('setExpTimeFromCmd', '[<expTime>]', self.setExpTimeFromCmd),
            ('moveToHome', '@(phi|theta|all) [<expTime>] [@noMCSexposure] [<visit>] [<maskFile>] '
                           '[<designId>] [@thetaCCW]', self.moveToHome),

            ('setCobraMode', '@(phi|theta|normal)', self.setCobraMode),
            ('setGeometry', '@(phi|theta) <runDir>', self.setGeometry),
            ('moveToPfsDesign',
             '<designId> [@twoStepsOff] [@shortExpOff] [@goHome] [@noTweak] [@skipFiducialInterferenceCheck] [@allowMaskedCobras] [@noBlindMove] [@aimLanding] [<visit>] [<expTime>] [<iteration>] [<tolerance>] [<maskFile>] [<targetMaskFile>] [<dotTarget>] [<dotLanding>] [<dotCalib>]',
             self.moveToPfsDesign),
            ('dotConfig', '[<dotLanding>] [<dotTarget>] [<dotLandingAim>] [@reset]', self.dotConfig),
            ('measureBlindMove', '', self.measureBlindMove),
            ('calibrateBlindMove',
             '<visits> [@operatingPoint] [<priorCalib>] [<minRuns>] [@dryRun]',
             self.calibrateBlindMove),
            ('validateBlindMove', '<calibId> <visits> [@dryRun]', self.validateBlindMove),
            ('rollbackBlindMove', '[<calibId>] [@dryRun]', self.rollbackBlindMove),
            ('moveToSafePosition', '[<expTime>] [<visit>] [<tolerance>] [<phiAngle>] [<thetaAngle>] [@noHome]', self.moveToSafePosition),
            ('makeMotorMap', '@(phi|theta) <stepsize> <repeat> [<totalsteps>] [@slowOnly] [@forceMove] [<visit>]',
             self.makeMotorMap),
            ('makeMotorMapGroups', '@(phi|theta) <stepsize> <repeat> [@(slowMap|fastMap)] [<cobraGroup>] [<visit>] [<expTime>]',
             self.makeMotorMapwithGroupsCmd),
            ('makeOntimeMap', '@(phi|theta) [<visit>]', self.makeOntimeMap),
            ('angleConverge', '@(phi|theta) <angleTargets> [<visit>]', self.angleConverge),
            ('targetConverge', '@(ontime|speed) <totalTargets> <maxsteps> [<visit>]', self.targetConverge),
            ('motorOntimeSearch', '@(phi|theta) [<visit>]', self.motorOntimeSearch),
            ('calculateBoresight', '<frameIds> [@writeToDB]', self.calculateBoresight),
            ('testCamera', '[<visit>]', self.testCamera),
            ('testIteration', '[<visit>] [<expTime>] [<cnt>]', self.testIteration),
            ('expose', '[<visit>] [<expTime>] [<cnt>]', self.testIteration),  # New alias
            ('testLoop', '[<visit>] [<expTime>] [<cnt>] [@noMatching]',
             self.testIteration),  # Historical alias.
            ('cobraMoveSteps', '@(phi|theta) <stepsize> [<maskFile>] [<applyScaling>] [<cnt>]', self.cobraMoveStepsCmd),
            ('cobraMoveAngles','@(phi|theta) <angle> [<maskFile>] [<visit>] [<designId>] [<expTime>] [@(genPfsConfig)]',
             self.cobraMoveAngles),
            ('loadDotScales', '[<filename>]', self.loadDotScales),
            ('updateDotLoop', '<filename> [<stepsPerMove>] [@noMove]', self.updateDotLoop),
            ('testDotMove', '[<stepsPerMove>]', self.testDotMove),
            ('setDb', '[<host>] [<user>] [<port>] [<dbname>]', self.setDb),
            ('moveToDotByFlux', '[@sweep] [<nRemaining>]', self.moveToDotByFlux)
        ]

        # Define typed command arguments for the above commands.
        self.keys = keys.KeysDictionary("fps_fps", (1, 1),
                                        keys.Key("cnt", types.Int(), help="times to run loop"),
                                        keys.Key("angle", types.Int(), help="arm angle"),
                                        keys.Key("designId", types.Long(), help="PFS design ID"),
                                        keys.Key("stepsize", types.Int(), help="step size of motor"),
                                        keys.Key("totalsteps", types.Int(), help="total step for motor"),
                                        keys.Key("cobraGroup", types.Int(),
                                                 help="cobra group for avoid collision"),
                                        keys.Key("repeat", types.Int(),
                                                 help="number of iteration for motor map generation"),
                                        keys.Key("angleTargets", types.Int(),
                                                 help="Target number for angle convergence"),
                                        keys.Key("totalTargets", types.Int(),
                                                 help="Target number for 2D convergence"),
                                        keys.Key("maxsteps", types.Int(),
                                                 help="Maximum step number for 2D convergence test"),
                                        keys.Key("xml", types.String(), help="XML filename"),
                                        keys.Key("datapath", types.String(),
                                                 help="Mock data for simulation mode"),
                                        keys.Key("runDir", types.String(), help="Directory of run data"),
                                        keys.Key("frameIds", types.Int() * (1,),
                                                 help="MCS frames to calculate the boresight from"),
                                        keys.Key("visit", types.Int(), help="PFS visit to use"),
                                        keys.Key("frameId", types.Int(), help="PFS Frame ID"),
                                        keys.Key("iteration", types.Int(), help="Interation number"),
                                        keys.Key("overshootFraction", types.Float(),
                                                 help="fraction past dot center toward outer edge (0=center, 1=outer edge)"),
                                        keys.Key("tolerance", types.Float(), help="Tolerance distance in mm"),
                                        keys.Key("id", types.Long(),
                                                 help="pfsDesignId, to define the target fiber positions"),
                                        keys.Key("maskFile", types.String(), help="mask filename for cobra"),
                                        keys.Key("targetMaskFile", types.String(),
                                                 help="mask filename of the cobras sent to their design target, "
                                                      "the other working cobras going to their black dot"),
                                        keys.Key("mask", types.Int(), help="mask for power and/or reset"),
                                        keys.Key("expTime", types.Float(), help="Seconds for exposure"),
                                        keys.Key("theta", types.Float(), help="Distance to move theta"),
                                        keys.Key("phi", types.Float(), help="Distance to move phi"),
                                        keys.Key("thetaAngle", types.Float() ,units='deg',
                                                 help="Angle (deg) to move theta to"),
                                        keys.Key("phiAngle", types.Float(), units='deg',
                                                 help="Angle (deg) to move phi to"),
                                        keys.Key("board", types.Int(), help="board index 1-84"),
                                        keys.Key("stepsPerMove", types.Int(),
                                                 help="number of steps per move"),
                                        keys.Key("applyScaling", types.String(),
                                                 help="scaling filename for cobra"),

                                        keys.Key("host", types.String(), help="opdb hostname"),
                                        keys.Key("user", types.String(), help="opdb user name"),
                                        keys.Key("dbname", types.String(), help="opdb db name"),
                                        keys.Key("port", types.Int(), help="opdb port"),
                                        keys.Key("designName", types.String(), help="pfsDesign name"),
                                        keys.Key("dotTarget", types.Float(), help="dot fraction the blind push aims at"),
                                        keys.Key("nRemaining", types.Int()),
                                        keys.Key("dotLanding", types.Float(),
                                                 help="dot fraction the ramp lands at"),
                                        keys.Key("dotThetaOffset", types.Float(),
                                                 help="degrees the black dots are turned about "
                                                      "their cobra centres, to measure the blind move"),
                                        keys.Key("visits", types.Int() * (1,),
                                                 help="visits of cobra_blind_move"),
                                        keys.Key("minRuns", types.Int(),
                                                 help="runs of each move a cobra needs to be "
                                                      "calibrated by an operating-point fit"),
                                        keys.Key("priorCalib", types.Int(),
                                                 help="blind-move calibration the operating-point "
                                                      "runs were aimed through; the one their rows "
                                                      "record if absent"),
                                        keys.Key("calibId", types.Int(),
                                                 help="blind-move calibration identifier"),
                                        keys.Key("dotLandingAim", types.Bool('off', 'on'),
                                                 help="whether the landing of a calibrated cobra "
                                                      "is aimed"),
                                        keys.Key("dotCalib", types.String(),
                                                 help="blind-move calibration to aim through: "
                                                      "an id, or none"),
                                        )

        self.logger = logging.getLogger('fps')
        self.logger.setLevel(logging.INFO)

        self.fpgaHost = 'fpga'
        self.p = None
        self.simDataPath = None
        self._db = None

        self.xml = None
        self.homeReference = None

        if self.actor.cc is not None:
            eng.setCobraCoach(self.actor.cc)

        self.atPhis = None
        self.atThetas = None

    # .cc and .db live in the actor, so that we can reload safely.
    @property
    def cc(self):
        """The CobraCoach, connected to the FPGA.

        When fps has none, connecting is tried once more.

        Raises
        ------
        RuntimeError
            No FPGA connection could be made.
        """
        if self.actor.cc is None:
            cmd = self.actor.bcast
            cmd.warn('text="fps has no FPGA connection, reconnecting..."')
            try:
                self._connectCobraCoach(cmd)
            except Exception as e:
                raise RuntimeError(f'fps has no FPGA connection and reconnecting failed ({e}); '
                                   'check the PFI is powered, then run "fps loadModel"') from e

        return self.actor.cc

    @cc.setter
    def cc(self, newValue):
        self.actor.cc = newValue

    def setDb(self, cmd):
        """Set parts of the db URI.

        Override the pfs_instadata config parts of the db URI. If not are set
        reverts to the default values.
        """
        config = self.actor.actorConfig
        cmdKeys = cmd.cmd.keywords

        if 'user' in cmdKeys:
            user = str(cmdKeys['user'].values[0])
        else:
            user = config['db']['user']

        if 'host' in cmdKeys:
            host = str(cmdKeys['host'].values[0])
        else:
            host = config['db']['host']

        if 'port' in cmdKeys:
            port = int(cmdKeys['port'].values[0])
        else:
            port = config['db']['port']

        if 'dbname' in cmdKeys:
            dbname = str(cmdKeys['dbname'].values[0])
        else:
            dbname = config['db']['dbname']

        opdb.OpDB.set_default_connection(host=host,
                                         user=user,
                                         port=port,
                                         dbname=dbname)
        dbConfig = (user, host, port, dbname)

        cmd.finish(f'text="set db config to {dbConfig}')

    def connectToDB(self, cmd=None):
        """connect to the database if not already connected.

        ALL code should use this method to connect to the database."""

        if self._db is not None:
            return self._db

        if cmd is None:
            cmd = self.actor.bcast

        try:
            self._db = opdb.OpDB()
        except Exception as e:
            raise RuntimeError(f"unable to connect to the database: {e}")

        if cmd is not None:
            cmd.inform(f'text="Connected to Database at {self._db.dsn}"')

        return self._db

    def fpgaSim(self, cmd):
        """Turn on/off simulalation mode of FPGA"""
        cmdKeys = cmd.cmd.keywords
        datapath = cmd.cmd.keywords['datapath'].values[0] if 'datapath' in cmdKeys else None

        simOn = 'on' in cmdKeys
        simOff = 'off' in cmdKeys

        my_env = os.environ.copy()

        if simOn is True:
            self.fpgaHost = 'localhost'
            self.logger.info(f'Starting a FPGA simulator.')
            self.p = sub.Popen(['fpgaSim'], env=my_env)

            self.logger.info(f'FPGA simulator started with PID = {self.p.pid}.')
            if datapath is None:
                self.logger.warn(f'FPGA simulator is ON but datapath is not given.')
            self.simDataPath = datapath

        if simOff is True:
            self.fpgaHost = 'fpga'

            self.logger.info(f'Stopping FPGA simulator.')
            self.simDataPath = None

            os.kill(self.p.pid, signal.SIGKILL)
            os.kill(self.p.pid + 1, signal.SIGKILL)

        cmd.finish(f"text='fpgaSim command finished.'")

    def loadModel(self, cmd, doFinish=True):
        """ Loading cobra Model"""
        cmdKeys = cmd.cmd.keywords
        xml = cmdKeys['xml'].values[0] if 'xml' in cmdKeys else None

        # Decide which XML to use
        if xml is not None:
            # If there is a new XML specified, use it
            cmd.inform(f'text="Using specified XML file: {xml}"')
            self.xml = pathlib.Path(xml)
        elif self.xml is not None:
            # If no new XML is specified but a previously loaded XML exists, use the loaded one
            xml = str(self.xml)  # Convert to string for later use
            cmd.inform(f'text="Using previously loaded XML file: {xml}"')
        self._connectCobraCoach(cmd)

        diag = cmd.finish if doFinish else cmd.inform
        diag(f"text='Loaded model = {self.xml}'")

    def _connectCobraCoach(self, cmd):
        """Build a CobraCoach on self.xml, connect it to the FPGA and make it fps's.

        The CobraCoach is only handed over once connected: when connecting fails, fps keeps
        the one it had, or none.

        Parameters
        ----------
        cmd : `actorcore.Command`
        """
        if self.xml is None:
            butlerResource = butler.Butler()
            self.xml = pathlib.Path(butlerResource.getPath("moduleXml", moduleName="ALL", version=""))
            cmd.inform(f'text="Loading default XML file: {self.xml}"')

        self.logger.info(f'Input XML file = {self.xml}')
        cmd.inform(f"text='Connecting to %s FPGA, simDataPath=%s'" % ('real' if self.fpgaHost == 'fpga' else 'simulator',
                                                                      self.simDataPath))

        cc = cobraCoach.CobraCoach(self.fpgaHost, loadModel=False, simDataPath=self.simDataPath,
                                   actor=self.actor, cmd=cmd)
        cc.loadModel(file=pathlib.Path(self.xml))

        self.cc = cc
        eng.setCobraCoach(cc)
        self.refreshHomeReference(cmd)

    def refreshHomeReference(self, cmd):
        """Read the latest validated home reference of the loaded model; warn when there is none or
        when it is older than actorConfig['homeReference']['maxAgeDays'] (7 by default).

        Returns
        -------
        `int` or `None`, the reference mcs_frame_id.
        """
        try:
            if self.homeReference is None or self.homeReference.model is not self.cc.calibModel:
                self.homeReference = homeRef.HomeReference(self.cc.calibModel)
            frameId = self.homeReference.refresh(self.connectToDB(cmd))
        except Exception as e:
            cmd.warn(f'text="home reference not read: {e}"')
            return None
        name = self.homeReference.name
        if frameId is None:
            cmd.warn(f'text="no home reference for {name}"')
            return None
        try:
            # taken_at is in the clock of the mcs host: the age is counted to the latest frame's
            now = self.connectToDB(cmd).query_scalar('SELECT taken_at FROM mcs_exposure '
                                                     'ORDER BY mcs_frame_id DESC LIMIT 1')
            age = self.homeReference.age(pd.Timestamp(now))
            tooOld = age > pd.Timedelta(days=self._homeReferenceConfig().get('maxAgeDays', 7.0))
        except Exception as e:
            cmd.warn(f'text="home reference of {name}: frame {frameId}, age not known: {e}"')
            return frameId
        report = cmd.warn if tooOld else cmd.inform
        report(f'text="home reference of {name}: frame {frameId}, {age} old"')
        return frameId

    def _plateConfig(self):
        config = dict(PLATE_DEFAULTS)
        config.update(self.actor.actorConfig.get('plateTransform') or {})
        return config

    def setPlateCorrection(self, cmd, cobras):
        """With actorConfig['plateTransform']['record'], fit the plate transform of the convergence from now on
        against the current home reference (`ics.cobraCharmer.plateTransform.ConvergencePlate`); with its 'apply'
        too, move the positions measured of `cobras` (bool per cobra) into the frame of the model's centres.
        Never raises."""
        self.clearPlateCorrection()
        try:
            self._setPlateCorrection(cmd, cobras)
        except Exception as e:
            self.clearPlateCorrection()
            reason = str(e).replace('"', "'")
            cmd.warn(f'text="no plate transform: {reason}"')

    def _setPlateCorrection(self, cmd, cobras):
        config = self._plateConfig()
        if not config['record'] or not len(config['anchors']):
            return
        if self.homeReference is None or self.homeReference.frameId is None:
            cmd.warn('text="no home reference: no plate transform"')
            return
        apply = bool(config['apply'])
        self.cc.plateCorrection = plateTf.ConvergencePlate(
            self.homeReference, config['anchors'], critical=config['critical'], cobras=cobras, apply=apply,
            fit={k: config[k] for k in plateTf.FIT_KEYS if k in config})
        what = f'applied to {int(cobras.sum())} cobras' if apply else 'recorded only'
        cmd.inform(f'text="plate transform, home reference {self.homeReference.frameId}: {what}"')

    def recordPlateTransform(self, cmd, visit):
        """Write the convergence's plate transform (``plate_transform``); never raises."""
        plate = self.cc.plateCorrection
        if plate is None:
            return
        try:
            row = plate.row(visit)
            if row is None:
                return
            self.connectToDB(cmd).insert_kw('plate_transform', **row)
            cmd.inform(f'text="plate transform of visit {visit}: {plate.source}'
                       f'{"" if row["failure"] is None else "; last fit refused: " + row["failure"]}"')
        except Exception as e:
            reason = str(e).replace('"', "'")
            cmd.warn(f'text="plate transform of visit {visit} not recorded: {reason}"')

    def clearPlateCorrection(self):
        """Positions as measured again."""
        self.cc.plateCorrection = None

    def _homeReferenceConfig(self):
        return self.actor.actorConfig.get('homeReference') or {}

    def writeModel(self, cmd):
        """Save current model to XML file"""

        cmdKeys = cmd.cmd.keywords
        xml = cmdKeys['xml'].values[0]

        cmd.inform('text="writing {xml}..."')
        self.cc.calibModel.createCalibrationFile(xml)

        cmd.finish()

    def getPositionsForFrame(self, frameId):
        mcsData = self.nv.readCentroid(frameId)
        self.logger.info(f'mcs data {mcsData.shape[0]}')
        centroids = {'x': mcsData['centroidx'].values.astype('float'),
                     'y': mcsData['centroidy'].values.astype('float')}
        return centroids

    @staticmethod
    def dPhiAngle(target, source, doWrap=False, doAbs=False):
        d = np.atleast_1d(target - source)

        if doAbs:
            d[d < 0] += 2 * np.pi
            d[d >= 2 * np.pi] -= 2 * np.pi

            return d

        if doWrap:
            lim = np.pi
        else:
            lim = 2 * np.pi

        # d[d > lim] -= 2*np.pi
        d[d < -lim] += 2 * np.pi

        return d

    @staticmethod
    def _fullAngle(toPos, fromPos=None):
        """ Return ang of vector, 0..2pi """
        if fromPos is None:
            fromPos = 0 + 0j
        a = np.angle(toPos - fromPos)
        if np.isscalar(a):
            if a < 0:
                a += 2 * np.pi
            if a >= 2 * np.pi:
                a -= 2 * np.pi
        else:
            a[a < 0] += 2 * np.pi
            a[a >= 2 * np.pi] -= 2 * np.pi

        return a

    def ping(self, cmd):
        """Query the actor for liveness/happiness."""

        cmd.finish("text='Present and (probably) well'")

    def status(self, cmd):
        """Report status and version; obtain and send current data"""

        self.actor.sendVersionKey(cmd)
        self._informDotConfig(cmd)

        keyStrings = ['text="FPS Actor status report"']
        keyMsg = '; '.join(keyStrings)

        cmd.inform(keyMsg)
        cmd.diag(sys.path)
        cmd.diag('text="FPS ready to go."')
        cmd.finish()

    def _loadPfsDesign(self, cmd, designId):
        """ Return the pfsDesign for the given pfsDesignId. """

        cmd.warn(f'text="have a pfsDesignId={designId:#016x}, but do not know how to fetch it yet."')

        return None

    def reset(self, cmd):
        """Send the FPGA POWer command with a reset mask. """

        cmdKeys = cmd.cmd.keywords
        resetMask = cmdKeys['mask'].values[0] if 'mask' in cmdKeys else 0x3f

        self.cc.pfi.reset(resetMask)
        time.sleep(1)
        res = self.cc.pfi.diag()
        cmd.inform(f'text="diag = {res}"')

        self.loadModel(cmd)
        cmd.inform(f'text="Reload the XML file and connect to FPGA"')

        cmd.finish(f'text="XML = {self.xml}"')

    def power(self, cmd):
        """Send the FPGA POWer command with a sector mask. """

        cmdKeys = cmd.cmd.keywords
        powerMask = cmdKeys['mask'].values[0] if 'mask' in cmdKeys else 0x0

        self.cc.pfi.power(powerMask)
        time.sleep(1)
        res = self.cc.pfi.diag()
        cmd.finish(f'text="diag = {res}"')

    def hk(self, cmd):
        """Fetch FPGA HouseKeeing info for a board or entire PFI. """

        cmdKeys = cmd.cmd.keywords
        boards = [cmdKeys['board'].values[0]] if 'board' in cmdKeys else range(1, 85)
        short = 'short' in cmdKeys

        for b in boards:
            ret = self.cc.pfi.boardHk(b)
            error, t1, t2, v, f1, c1, f2, c2 = ret
            cmd.inform(f'text="board {b} error={error} temps=({t1:0.2f}, {t2:0.2f}) voltage={v:0.3f}"')
            if not short:
                for cobraId in range(len(f1)):
                    cmd.inform(f'text="    {cobraId + 1:2d}  {f1[cobraId]:0.2f} {c1[cobraId]:0.2f}    '
                               f'{f2[cobraId]:0.2f} {c2[cobraId]:0.2f}"')
        cmd.finish()

    def calib(self, cmd):
        """Run FPGA Piezo tuning info for one board or the entire PFI. """

        cmdKeys = cmd.cmd.keywords
        boards = [cmdKeys['board'].values[0]] if 'board' in cmdKeys else range(1, 85)
        clockwise = 'ccw' not in cmdKeys
        updateModel = 'updateModel' in cmdKeys

        # First, run the calibration step per-board, just to keep current requirements down.
        for b in boards:
            cmd.inform(f'text="calibrating board {b} {"cw" if clockwise else "ccw"} piezo frequencies"')
            ret = self.cc.pfi.calibrateFreq(board=b,
                                            clockwise=clockwise)
            time.sleep(1)

        # Then grab all the results at once.
        for b in boards:
            ret = self.cc.pfi.boardHk(b, updateModel=updateModel)
            error, t1, t2, v, f1, c1, f2, c2 = ret
            cmd.inform(f'text="board {b} error={error} temps=({t1:0.2f}, {t2:0.2f}) voltage={v:0.3f}"')
            for cobraId in range(len(f1)):
                cmd.inform(f'text="    {cobraId + 1:2d}  {f1[cobraId]:0.2f} {c1[cobraId]:0.2f}    '
                           f'{f2[cobraId]:0.2f} {c2[cobraId]:0.2f}"')
        cmd.finish()

    def powerOn(self, cmd):
        """Do what is required to power on all PFI sectors. """

        cmdKeys = cmd.cmd.keywords

        self.cc.pfi.power(0x0)
        time.sleep(1)
        self.cc.pfi.reset()
        time.sleep(1)
        res = self.cc.pfi.diag()
        cmd.inform(f'text="diag = {res}"')

        self.loadModel(cmd)

        cmd.inform(f'text="Reload the XML file and connect to FPGA"')

        cmd.finish(f'text="XML = {self.xml}"')

    def powerOff(self, cmd):
        """Do what is required to power off all PFI sectors """

        cmdKeys = cmd.cmd.keywords

        self.cc.pfi.power(0x23f)
        time.sleep(10)
        res = self.cc.pfi.diag()
        cmd.finish(f'text="diag = {res}"')

    def diag(self, cmd):
        """Read the FPGA sector inventory"""

        cmdKeys = cmd.cmd.keywords

        res = self.cc.pfi.diag()
        cmd.finish(f'text="diag = {res}"')

    def disconnect(self, cmd):
        pass

    def connect(self, cmd):
        """Connect to the FPGA and set up output tree. """

        cmdKeys = cmd.cmd.keywords

        #Power off the FPGA
        self.cc.pfi.power(0x23f)
        time.sleep(2)
        res = self.cc.pfi.diag()
        cmd.inform(f'text="diag = {res}"')

        # Poweer on the FPGA 
        self.cc.pfi.power(0x0)
        time.sleep(1)
        self.cc.pfi.reset()
        time.sleep(1)
        res = self.cc.pfi.diag()
        cmd.inform(f'text="diag = {res}"')

        if self.xml is not None:
            cmd.inform(f'text="Using previously loaded XML file: {self.xml}"')

        self._connectCobraCoach(cmd)

        cmd.finish(f"text='FPGA connected with model = {self.xml}'")


    def ledlight(self, cmd):
        """Turn on/off the fiducial fiber light"""
        cmdKeys = cmd.cmd.keywords

        light_on = 'on' in cmdKeys
        light_off = 'off' in cmdKeys

        if light_on:
            cmdString = f'led on'
            infoString = 'Turn on fiducial fibers'

        else:
            cmdString = f'led off'
            infoString = 'Turn off fiducial fibers'

        cmdVar = self.actor.cmdr.call(actor='peb', cmdStr=cmdString,
                                      forUserCmd=cmd, timout=10)

        self.logger.info(f'{infoString}')

    def loadDesign(self, cmd):
        """ Load our design from the given pfsDesignId. """

        designId = cmd.cmd.keywords['id'].values[0]

        try:
            design = self._loadPfsDesign(cmd, designId)
        except Exception as e:
            cmd.fail(f'text="Failed to load pfsDesign for pfsDesignId={designId}: {e}"')
            return

        fpsState.fpsState.setDesign(designId, design)
        cmd.finish(f'pfsDesignId={designId:#016x}')

    def getCobras(self, cobs):
        # cobs is 0-indexed list
        if cobs is None:
            cobs = np.arange(len(self.allCobras))

        # assumes module == 1 XXX
        return np.array(pfiControl.PFI.allocateCobraList(zip(np.full(len(cobs), 1), np.array(cobs) + 1)))

    def setCobraMode(self, cmd):
        cmdKeys = cmd.cmd.keywords

        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys
        normal = 'normal' in cmdKeys

        if phi is True:
            eng.setPhiMode()
            self.logger.info(f'text="Cobra is now in PHI mode"')

        if theta is True:
            eng.setThetaMode()
            self.logger.info(f'text="Cobra is now in THETA mode"')

        if normal is True:
            eng.setNormalMode()
            self.logger.info(f'text="Cobra is now in NORMAL mode"')

        cmd.finish(f"text='Setting cobra mode is finished'")

    def setGeometry(self, cmd):

        cmdKeys = cmd.cmd.keywords
        runDir = pathlib.Path(cmd.cmd.keywords['runDir'].values[0])

        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys
        if phi is True:
            eng.setPhiMode()
            self.cc.setPhiGeometryFromRun(runDir)
            self.logger.info(f'Using PHI geometry from {runDir}')
        else:
            eng.setThetaMode()

            center = np.load('/data/MCS/20210918_013/data/theta_center.npy')
            ccwHome = np.load('/data/MCS/20210918_013/data/ccwHome.npy')
            cwHome = np.load('/data/MCS/20210918_013/data/cwHome.npy')

            self.cc.setThetaGeometry(center, ccwHome, cwHome, angle=0)
            self.logger.info(f'Using THETA geometry from preset data')

            # self.cc.setThetaGeometryFromRun(runDir)
            # self.logger.info(f'Using THETA geometry from {runDir}')
        cmd.finish(f"text='Setting geometry is finished'")

    def setExpTimeFromCmd(self, cmd, doFinish=True):
        """Set the MCS exposure time from the command's expTime keyword.

        Parameters
        ----------
        cmd : `actorcore.Command`
            Current command, whose expTime keyword is read.  Without that keyword the
            exposure time is left unchanged.
        doFinish : `bool`
            Whether to finish `cmd`.  False when another command calls this as a step of
            its own.
        """
        cmdKeys = cmd.cmd.keywords
        expTime = cmdKeys['expTime'].values[0] if 'expTime' in cmdKeys else None
        self._setExpTime(cmd, expTime=expTime)

        if doFinish:
            cmd.finish()

    def _setExpTime(self, cmd, expTime):
        """Set the MCS exposure time used for subsequent exposures.

        Parameters
        ----------
        cmd : `actorcore.Command`
            Current command, used for logging.
        expTime : `float` or `None`
            Seconds.  None leaves the exposure time as it stands, so a command that does
            not name one cannot silently drop the camera back to its default.
        """
        if expTime is not None:
            self.cc.expTime = expTime

        cmd.inform(f'text="MCS expTime={self.cc.expTime}"')


    def testCamera(self, cmd):
        """Test camera and non-motion data: we do not provide target data or request match table """

        visit = self.actor.visitor.setOrGetVisit(cmd)
        frameNum = self.actor.visitor.getNextFrameNum()
        cmd.inform(f'text="frame={frameNum}"')
        ret = self.actor.cmdr.call(actor='mcs',
                                   cmdStr=f'expose object expTime=1.0 frameId={frameNum} noCentroid',
                                   forUserCmd=cmd, timeLim=30)
        if ret.didFail:
            raise RuntimeError("mcs expose failed")

        cmd.finish(f'text="camera ping={ret}"')

    def testIteration(self, cmd, doFinish=True):
        """Test camera and all non-motion data: we provide target table data """

        cmdKeys = cmd.cmd.keywords
        visit = self.actor.visitor.setOrGetVisit(cmd)
        cnt = cmdKeys["cnt"].values[0] \
            if 'cnt' in cmdKeys \
            else 1

        self.setExpTimeFromCmd(cmd, doFinish=False)

        for i in range(cnt):
            frameSeq = self.actor.visitor.frameSeq
            cmd.inform(f'text="taking frame {visit}.{frameSeq} ({i + 1}/{cnt}) and measuring centroids."')
            try:
                pos = self.cc.exposeAndExtractPositions()
            except RuntimeError:
                if not cmd.isAlive(): # failure already reported in cobraCoach.
                    return
                raise

            cmd.inform(f'text="found {len(pos)} spots in {visit}.{frameSeq} "')

        if doFinish:
            cmd.finish()

    def cobraMoveAngles(self, cmd):
        """Move cobra in angle. """
        visit = self.actor.visitor.setOrGetVisit(cmd)

        cmdKeys = cmd.cmd.keywords

        # Switch from default no centroids to default do centroids
        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys
        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        designId = cmdKeys['designId'].values[0] if 'designId' in cmdKeys else None
        doGenPfsConfig = 'genPfsConfig' in cmdKeys

        self.setExpTimeFromCmd(cmd, doFinish=False)
        # loading mask file and moving only cobra with bitMask==1
        goodIdx = self.loadGoodIdx(maskFile)

        cobras = self.cc.allCobras[goodIdx]

        angles = cmdKeys['angle'].values[0]

        if phi:
            phiMoveAngle = np.deg2rad(np.full(2394, angles))[goodIdx]
            thetaMoveAngle = None
        else:
            phiMoveAngle = None
            thetaMoveAngle = np.deg2rad(np.full(2394, angles))[goodIdx]

        self.cc.moveDeltaAngles(cobras, thetaMoveAngle,
                                phiMoveAngle, thetaFast=False, phiFast=False)

        self.atThetas = self.cc.cobraInfo['thetaAngle'].copy()
        self.atPhis = self.cc.cobraInfo['phiAngle'].copy()

        if doGenPfsConfig:
            self._buildPfsConfigFromMcs(cmd, visit=visit, designId=designId)

        cmd.finish('text="cobraMoveAngles completed"')

    def cobraMoveStepsCmd(self, cmd):
        """Move single cobra in steps. """
        cmdKeys = cmd.cmd.keywords

        # Switch from default no centroids to default do centroids
        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys
        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        applyScaling = cmdKeys['applyScaling'].values[0] if 'applyScaling' in cmdKeys else False
        stepsize = cmd.cmd.keywords['stepsize'].values[0]
        cnt = cmdKeys['cnt'].values[0] if 'cnt' in cmdKeys else 1

        self.cobraMoveSteps(maskFile=maskFile, applyScaling=applyScaling, stepsize=stepsize, theta=theta, phi=phi,
                            nreps=cnt)

        cmd.finish(f'text="cobraMoveSteps stepsize = {stepsize} completed"')

    def cobraMoveSteps(self, maskFile, stepsize, applyScaling=None, theta=False, phi=False, nreps=1):
        theta = False if phi else theta
        # loading mask file and moving only cobra with bitMask==1
        goodIdx = self.loadGoodIdx(maskFile)

        if applyScaling:
            scalingDf = pd.read_csv(applyScaling, index_col=0).sort_values('cobraId')
            if 'steps' in scalingDf.columns:
                stepsize = 1
                scaling = scalingDf.steps.to_numpy()
            else:
                column = 'scaling1' if stepsize > 0 else 'scaling2'
                scaling = scalingDf[column].to_numpy()
        else:
            scaling = np.ones(len(self.cc.allCobras))

        # cobraList = np.array([1240,2051,2262,2278,2380,2393])-1
        cobras = self.cc.allCobras[goodIdx]
        scaling = scaling[goodIdx]

        thetaSteps = np.ones(len(cobras))
        phiSteps = np.ones(len(cobras))

        if theta:
            self.logger.info(f'theta arm is activated, moving {stepsize} steps, applyScaling={applyScaling}')
            thetaSteps *= (scaling*stepsize)
            thetaSteps = thetaSteps.round().astype('int32')
        else:
            self.logger.info(f'phi arm is activated, moving {stepsize} steps, applyScaling={applyScaling}')
            phiSteps *= (scaling*stepsize)
            phiSteps = phiSteps.round().astype('int32')

        t0 = time.time()
        for i in range(nreps):
            t1 = time.time()
            self.cc.pfi.moveSteps(cobras, thetaSteps, phiSteps, thetaFast=False, phiFast=False)
            t2 = time.time()
            self.logger.info(f'moveSteps {i+1}/{nreps}: {t2-t1:0.3f} {t2-t0:0.3f}')

    @staticmethod
    def _depthText(stats):
        """One line of `blindMoveCalib.depthStatistics`, for an inform."""
        line = (f'n={stats["n"]} bias={stats["bias"]:+.3f} spread={stats["spread"]:.3f} '
                f'within0.05={stats["within_05"]:.0%}')
        if 'coverage' in stats:
            line += f' within0.10={stats["within_10"]:.0%} coverage={stats["coverage"]:.0%}'
        return line

    def calibrateBlindMove(self, cmd):
        """Fit a blind-move calibration from the cobra_blind_move rows of turned-dot visits.

        gain-lsq by default: every visit given enters the fit, and leaving each out in turn
        estimates its error.  With operatingPoint, the gains are measured on runs at one
        landing and target depth, see `_calibrateOperatingPoint`.
        The calibration is inserted, not made the default: that is validateBlindMove's.
        """
        cmdKeys = cmd.cmd.keywords
        visits = [int(v) for v in cmdKeys['visits'].values]
        db = self.connectToDB(cmd)
        try:
            meas = blindMoveCalib.loadMeasurements(db, visits)
        except ValueError as e:
            cmd.fail(f'text="calibrateBlindMove: {e}"')
            return
        try:
            _, tolerance = dotMove.dotApproach(self._convergenceConfig())
        except ValueError as e:
            cmd.fail(f'text="calibrateBlindMove: {e}"')
            return
        if 'operatingPoint' in cmdKeys:
            self._calibrateOperatingPoint(cmd, db, visits, meas, tolerance)
            return
        given = [key for key in ('priorCalib', 'minRuns') if key in cmdKeys]
        if given:
            cmd.fail(f'text="calibrateBlindMove: {", ".join(given)} only apply with operatingPoint"')
            return

        gains = blindMoveCalib.fitGains(meas, tolerance=tolerance)
        calibrated = gains[gains.calibrated]
        if not len(calibrated):
            cmd.fail(f'text="calibrateBlindMove: no cobra calibrated over visits {visits}"')
            return
        loo = blindMoveCalib.depthStatistics(blindMoveCalib.leaveOneOut(meas, tolerance=tolerance))
        fromAllRows = gains.index[gains.fromAllRows].tolist()
        cmd.inform(f'text="calibrateBlindMove: {len(calibrated)} of {len(gains)} cobras '
                   f'calibrated over {len(visits)} visits, median gains '
                   f'{calibrated.landing_gain.median():.3f} / {calibrated.target_gain.median():.3f}"')
        self._informFromAllRows(cmd, fromAllRows, tolerance)
        if loo['n']:
            cmd.inform(f'text="calibrateBlindMove: leave-one-out {self._depthText(loo)}"')
        else:
            cmd.warn(f'text="calibrateBlindMove: leave-one-out scored no cobra; it needs at least '
                     f'{blindMoveCalib.MIN_RUNS + 1} visits"')

        if 'dryRun' in cmdKeys:
            cmd.finish('text="calibrateBlindMove: dry run, nothing inserted"')
            return
        calibId = blindMoveCalib.insertCalibration(
            db, visits, gains, loo, parameters=dict(approachTolerance=tolerance, fromAllRows=fromAllRows))
        cmd.inform(f'blindMoveCalibId={calibId}')
        cmd.finish(f'text="calibrateBlindMove: inserted calibration {calibId}, the default only '
                   f'once validateBlindMove passes"')

    def _calibrateOperatingPoint(self, cmd, db, visits, meas, tolerance):
        """Measure a calibration on runs at one operating point, see
        `blindMoveCalib.fitOperatingPoint`, fitting the runs within `tolerance` of their
        approach.  The prior it is compared with and recorded against is priorCalib, else the
        calibration the rows were aimed through, else none.

        The parameters are `blindMoveCalib.OPERATING_POINT`, overridden by fps.yaml
        blindMoveOperatingPoint and minRuns by the keyword.
        """
        cmdKeys = cmd.cmd.keywords
        try:
            dotLanding, dotTarget = blindMoveCalib.operatingPointOf(meas)
        except ValueError as e:
            cmd.fail(f'text="calibrateBlindMove: visits {visits}: {e}"')
            return
        params = self.actor.actorConfig.get('blindMoveOperatingPoint', {})
        unknown = sorted(set(params) - set(blindMoveCalib.OPERATING_POINT))
        if unknown:
            cmd.fail(f'text="calibrateBlindMove: unknown blindMoveOperatingPoint keys in fps.yaml: '
                     f'{unknown}"')
            return

        try:
            priorId = (int(cmdKeys['priorCalib'].values[0]) if 'priorCalib' in cmdKeys
                       else blindMoveCalib.aimingCalibOf(meas))
            prior = None if priorId is None else blindMoveCalib.loadGains(db, priorId)
        except ValueError as e:
            cmd.fail(f'text="calibrateBlindMove: {e}"')
            return
        minRuns = int(cmdKeys['minRuns'].values[0]) if 'minRuns' in cmdKeys else None
        gains, summary = blindMoveCalib.fitOperatingPoint(meas, prior=prior, params=params,
                                                         minRuns=minRuns, tolerance=tolerance)

        calibrated = gains[gains.calibrated]
        if not len(calibrated):
            cmd.fail(f'text="calibrateBlindMove: no cobra calibrated over visits {visits}"')
            return
        aimed = 'at the motor map' if priorId is None else f'aimed through {priorId}'
        cmd.inform(f'text="calibrateBlindMove: operating point landing {dotLanding} target '
                   f'{dotTarget}, {aimed}: {len(calibrated)} of {len(gains)} cobras '
                   f'calibrated, median gains {calibrated.landing_gain.median():.3f} / '
                   f'{calibrated.target_gain.median():.3f}"')
        for move in ('landing', 'push'):
            m = summary[move]
            shift = summary.get('prior', {}).get(move)
            fromPrior = ('' if shift is None else f'; from the prior median {shift["median"]:+.3f} '
                                                  f'spread {shift["tau"]:.3f}')
            cmd.inform(f'text="calibrateBlindMove: {move} per-run noise {m["noise"]:.3f}, drift '
                       f'{m["drift"]:.3f} and fleet trend {m["trend"]:+.4f} per run, {m["nRejected"]} runs rejected, '
                       f'{m["nSplit"]} cobras from their later runs{fromPrior}"')
        for reason, n in gains.reason.value_counts().items():
            cmd.inform(f'text="calibrateBlindMove: {n} cobras not calibrated: {reason}"')
        self._informFromAllRows(cmd, summary['fromAllRows'], tolerance)

        if 'dryRun' in cmdKeys:
            cmd.finish('text="calibrateBlindMove: dry run, nothing inserted"')
            return
        calibId = blindMoveCalib.insertCalibration(
            db, visits, gains, None, minRuns=summary['minRuns'],
            model=blindMoveCalib.OPERATING_POINT_MODEL,
            modelVersion=blindMoveCalib.OPERATING_POINT_VERSION, priorCalibId=priorId,
            dotLanding=dotLanding, dotTarget=dotTarget, parameters=summary)
        cmd.inform(f'blindMoveCalibId={calibId}')
        cmd.finish(f'text="calibrateBlindMove: inserted calibration {calibId}, the default only '
                   f'once validateBlindMove passes"')

    @staticmethod
    def _informFromAllRows(cmd, cobraIds, tolerance):
        """Report the cobras a calibration fitted with all their measured runs, too few of
        them having started within `tolerance` of the approach."""
        if cobraIds:
            shown = ', '.join(str(c) for c in cobraIds[:20]) + (', ...' if len(cobraIds) > 20 else '')
            cmd.inform(f'text="calibrateBlindMove: {len(cobraIds)} cobras fitted with all their runs, '
                       f'too few starting within {tolerance} of the approach: {shown}"')

    def validateBlindMove(self, cmd):
        """Make a blind-move calibration the default, if the visits aimed through it pass."""
        cmdKeys = cmd.cmd.keywords
        calibId = int(cmdKeys['calibId'].values[0])
        visits = [int(v) for v in cmdKeys['visits'].values]
        self._validateBlindMove(cmd, calibId, visits, reason='validation',
                                dryRun='dryRun' in cmdKeys, againstDefault=True)

    def rollbackBlindMove(self, cmd):
        """Make an earlier blind-move calibration the default again, re-checked on the visits
        of its last validation.

        Without calibId, the newest validated calibration other than the current default,
        so two rollbacks in a row return to where they started; calibId reaches further back.
        """
        cmdKeys = cmd.cmd.keywords
        db = self.connectToDB(cmd)
        current = blindMoveCalib.defaultCalibId(db)
        if current is None:
            cmd.fail('text="rollbackBlindMove: no default calibration to roll back from"')
            return

        if 'calibId' in cmdKeys:
            calibId = int(cmdKeys['calibId'].values[0])
            if calibId == current:
                cmd.fail(f'text="rollbackBlindMove: calibration {calibId} is already the default"')
                return
            previous = blindMoveCalib.lastValidation(db, calibId=calibId)
            if previous is None:
                cmd.fail(f'text="rollbackBlindMove: calibration {calibId} was never validated"')
                return
        else:
            previous = blindMoveCalib.lastValidation(db, notCalibId=current)
            if previous is None:
                cmd.fail('text="rollbackBlindMove: no earlier validated calibration; to stop '
                         'aiming, turn convergence.dotCalibration off"')
                return

        self._validateBlindMove(cmd, previous['blind_move_calib_id'], previous['visits'],
                                reason=f'rollback from {current}', dryRun='dryRun' in cmdKeys)

    def _validateBlindMove(self, cmd, calibId, visits, reason, dryRun=False, againstDefault=False):
        """Check calibration `calibId` on `visits` and, if it passes, make it the default.

        With againstDefault, it must also do no worse on those visits than the current
        default, if another.
        """
        db = self.connectToDB(cmd)
        try:
            gains = blindMoveCalib.loadGains(db, calibId)
            meas = blindMoveCalib.loadMeasurements(db, visits)
            current = blindMoveCalib.defaultCalibId(db)
            reference = (None if not againstDefault or current is None or current == calibId
                         else blindMoveCalib.loadGains(db, current))
        except ValueError as e:
            cmd.fail(f'text="validateBlindMove: {e}"')
            return

        criteria = self.actor.actorConfig.get('blindMoveValidation', {})
        try:
            alsoUnaimed = not self._convergenceConfig().get('dotLandingAim', False)
            passed, stats, failures = blindMoveCalib.validate(meas, gains, calibId, criteria=criteria,
                                                              reference=reference, alsoUnaimed=alsoUnaimed)
        except KeyError as e:
            cmd.fail(f'text="validateBlindMove: blindMoveValidation in fps.yaml: {e}"')
            return
        hours = blindMoveCalib.hoursAfterCalibration(db, calibId, visits)
        cmd.inform(f'text="validateBlindMove: calibration {calibId} on visits {visits}, '
                   f'{hours:.1f} h after its last run: {self._depthText(stats)}"')
        if stats['landing']['n']:
            landing = stats['landing']
            cmd.inform(f'text="validateBlindMove: landing depth less dotLanding: '
                       f'{self._depthText(landing)}; short by more than 0.08: '
                       f'{landing["short"]:.1%}, of the calibrated {landing["shortCalibrated"]:.1%}"')
        if stats['landingSlow']['n']:
            cmd.inform(f'text="validateBlindMove: landing of the cobras calibrated below '
                       f'{blindMoveCalib.SLOW_LANDING_GAIN}: {self._depthText(stats["landingSlow"])}"')
        for key, unaimed in (('regression', ''), ('regressionUnaimed', ', landing unaimed')):
            if key not in stats:
                continue
            rms = stats[key]
            cmd.inform(f'text="validateBlindMove: counterfactual rms less the median, clipped at '
                       f'{blindMoveCalib.REGRESSION_CLIP} (raw){unaimed}, against calibration {current}: '
                       + ', '.join(f'{move} {rms["calibration"][move]:.3f} '
                                   f'({rms["calibration"][move + "Unclipped"]:.3f}) vs '
                                   f'{rms["reference"][move]:.3f} ({rms["reference"][move + "Unclipped"]:.3f})'
                                   for move in ('landing', 'final')) + '"')
        if not passed:
            cmd.fail(f'text="validateBlindMove: calibration {calibId} not validated: '
                     f'{"; ".join(failures)}"')
            return
        if dryRun:
            cmd.finish(f'text="validateBlindMove: calibration {calibId} passes; dry run, the '
                       f'default is unchanged"')
            return
        blindMoveCalib.insertValidation(db, calibId, visits, stats, reason)
        cmd.finish(f'text="validateBlindMove: calibration {calibId} is the default ({reason})"')

    def measureBlindMove(self, cmd):
        """Take one MCS frame of the fleet where the last dot convergence left it.

        On turned dots (createBlackDotDesign dotThetaOffset=) the push of moveToPfsDesign
        ends in view of MCS, and this frame, the next of the same visit, is what measures
        it.  Taken after moveToPfsDesign has written its pfsConfig, it is never the
        iteration that pfsConfig is finalised from.

        Identification is `previous`: this frame has no cobra_target, and against the cobra
        centres mcs would match a cobra near full extension to its neighbour.  The restore
        runs from a finally and replies on this command, so the MCS is left as the next
        convergence expects it.
        """
        if self.dotTracker is None:
            cmd.fail('text="measureBlindMove: no dot convergence to measure; '
                     'run moveToPfsDesign on a black-dot design first"')
            return

        if not self.switchFMethod(cmd, 'previous'):
            return
        # The frame is taken for this command, in the visit of the convergence.
        self.actor.visitor.cmd = cmd
        recorded = True
        try:
            positions = self.cc.exposeAndExtractPositions()
            nSeen = int(self.cc.cobraInfo['detected'][self.dotCobras].sum())
            cmd.inform(f'text="measureBlindMove: {nSeen}/{len(self.dotCobras)} dot cobras '
                       f'measured, visit={self.actor.visitor.visit}"')
            if self.dotRun is not None and self.dotRun['dotThetaOffset']:
                recorded = self._recordBlindMoves(cmd, positions)
        finally:
            restored = self.switchFMethod(cmd, 'target')

        if not restored:
            return
        # On turned dots the rows are what the frame is for: a calibration counting this
        # visit would find nothing to fit.
        if not recorded:
            cmd.fail(f'text="measureBlindMove: frame taken, but the blind moves of visit '
                     f'{self.actor.visitor.visit} were not recorded"')
            return
        cmd.finish('text="measureBlindMove done"')

    DOT_CONFIG_KEYS = ('dotLanding', 'dotTarget', 'dotLandingAim')
    """The fps.yaml convergence values dotConfig may override."""

    def _convergenceConfig(self):
        """The fps.yaml convergence section, with the values dotConfig has set."""
        return {**self.actor.actorConfig.get('convergence', {}), **self.actor.dotOverride}

    def _informDotConfig(self, cmd):
        """Generate the dotConfig keyword: landing, target, landing aim and their source."""
        config = self._convergenceConfig()
        try:
            landing, target = dotMove.dotDepths(config)
        except ValueError as e:
            cmd.warn(f'text="dotConfig: {e}"')
            return
        source = 'override' if self.actor.dotOverride else 'config'
        cmd.inform(f'dotConfig={landing:g},{target:g},'
                   f'{"on" if config.get("dotLandingAim", False) else "off"},{source}')

    def dotConfig(self, cmd):
        """Set the dot convergence's dotLanding, dotTarget and dotLandingAim until fps restarts,
        in place of fps.yaml's; with reset, return to fps.yaml.  Without keywords, report them.

        moveToPfsDesign keywords take precedence over these for their convergence.  A
        landing and target that a convergence would refuse are refused, and the values in
        force kept.
        """
        cmdKeys = cmd.cmd.keywords
        given = {name: cmdKeys[name].values[0] for name in self.DOT_CONFIG_KEYS if name in cmdKeys}
        if 'reset' in cmdKeys:
            if given:
                cmd.fail('text="dotConfig: reset takes no value"')
                return
            self.actor.dotOverride.clear()
        elif given:
            override = {**self.actor.dotOverride, **given}
            if 'dotLandingAim' in override:
                override['dotLandingAim'] = bool(override['dotLandingAim'])
            try:
                dotMove.dotDepths({**self.actor.actorConfig.get('convergence', {}), **override})
            except ValueError as e:
                cmd.fail(f'text="dotConfig: {e}"')
                return
            self.actor.dotOverride = override
        self._informDotConfig(cmd)
        cmd.finish()

    def _dotCalibration(self, cmd, requested, enabled):
        """The blind-move calibration a convergence aims its dot cobras through.

        Parameters
        ----------
        cmd : `Command`
        requested : `str` or None
            dotCalib keyword: a calibration id, or none.
        enabled : `bool`
            convergence.dotCalibration: whether to use the default calibration otherwise.

        Returns
        -------
        (`int`, `pandas.DataFrame`) or (None, None)
            The calibration id and its gains, None for no aiming.

        Raises
        ------
        Exception
            If a requested calibration cannot be loaded, an unknown id or no database
            alike.  The default failing to load only warns, and the convergence goes
            unaimed.
        """
        if requested is not None and requested.strip().lower() == 'none':
            cmd.inform('text="dotCalib: none requested, the push is not aimed"')
            return None, None

        if requested is not None:
            try:
                calibId = int(requested)
            except ValueError:
                raise ValueError(f'{requested!r} is neither a calibration id nor none')
            gains = blindMoveCalib.loadGains(self.connectToDB(cmd), calibId)
            cmd.inform(f'text="dotCalib: aiming through calibration {calibId}, as requested"')
            return calibId, gains

        if not enabled:
            cmd.inform('text="dotCalib: convergence.dotCalibration is off, the push is not aimed"')
            return None, None

        try:
            db = self.connectToDB(cmd)
            calibId = blindMoveCalib.defaultCalibId(db)
            if calibId is None:
                cmd.warn('text="dotCalib: no validated calibration, the push is not aimed"')
                return None, None
            gains = blindMoveCalib.loadGains(db, calibId)
        except Exception as e:
            reason = str(e).replace('"', "'")
            cmd.warn(f'text="dotCalib: default calibration not loaded ({reason}), the push is '
                     f'not aimed"')
            return None, None
        cmd.inform(f'text="dotCalib: aiming through calibration {calibId}, the default"')
        return calibId, gains

    def _recordBlindMoves(self, cmd, positions):
        """Insert the measured landing and push of every dot cobra into opdb, once.

        Returns
        -------
        `bool`
            Whether the rows were inserted.  A failure is reported, not raised.
        """
        visit = self.actor.visitor.visit
        if self.dotTracker.lastPush is None:
            cmd.warn(f'text="measureBlindMove: no push of visit {visit} to record"')
            return False
        try:
            db = self.connectToDB(cmd)
            run = self.dotRun
            records = dotMove.blindMoveRecords(self.cc, self.dotTracker, self.dotCobras, visit,
                                               db, positions, run['landingFraction'],
                                               goHome=run['goHome'], dataDir=run['dataDir'],
                                               theta=run['theta'],
                                               phiLandingCommand=run['phiLandingCommand'],
                                               calibId=run['calibId'],
                                               approachFraction=run['approachFraction'])
            db.insert_dataframe(dotMove.BLIND_MOVE_TABLE, records)
            cmd.inform(f'text="measureBlindMove: {len(records)} rows inserted into '
                       f'{dotMove.BLIND_MOVE_TABLE}, visit={visit}"')
            self.dotRun = None
            return True
        except Exception as e:
            reason = str(e).replace('"', "'")
            cmd.warn(f'text="measureBlindMove: blind moves of visit {visit} not recorded ({reason})"')
            return False

    def switchFMethod(self, cmd, method):
        """Set the method the MCS identifies fibers by.

        `target` matches each spot against the position it was commanded to, which is
        what a convergence needs; `previous` matches against the last frame, which is
        what a sequence moving cobras with no target in hand needs.  The setting lives in
        the MCS actor and outlives the command that changed it, so a sequence that leaves
        it on `previous` silently mis-identifies every spot of the next convergence.

        Parameters
        ----------
        cmd : the command being served; failed on error before returning.
        method : `str`
            `target` or `previous`.

        Returns
        -------
        `bool`
            False once the command has been failed, so the caller can simply return.
        """
        cmdVar = self.actor.cmdr.call(actor='mcs', cmdStr=f'switchFMethod fMethod={method}',
                                      forUserCmd=cmd, timeLim=60)
        if cmdVar.didFail:
            cmd.fail(f'text="setting MCS fMethod={method} failed: '
                     f'{cmdUtils.interpretFailure(cmdVar)}"')

        return not cmdVar.didFail

    def makeMotorMapwithGroupsCmd(self, cmd):
        """Run the grouped motor maps with the MCS left as the next command expects it.

        The identification method has to be `previous` throughout -- a motor map moves
        cobras with no commanded target to match a spot against -- and `target` again
        afterwards.  The restore runs from a finally so that a sequence which raises, or
        is interrupted, still hands the MCS back in the state a convergence assumes,
        rather than leaving it for the next command to discover.
        """
        # Motor maps move cobras with no commanded target to match against.
        if not self.switchFMethod(cmd, 'previous'):
            return

        try:
            self.makeMotorMapwithGroups(cmd)
        finally:
            cmd = self.actor.bcast
            # Leave it as a convergence expects to find it.
            self.switchFMethod(cmd, 'target')
            # reloading default xml file
            self.loadModel(cmd, doFinish=False)

    def makeMotorMapwithGroups(self, cmd):
        """
            Making theta and phi motor map in three groups for avoiding dots.
        """
        cmdKeys = cmd.cmd.keywords

        repeat = cmd.cmd.keywords['repeat'].values[0]
        stepsize = cmd.cmd.keywords['stepsize'].values[0]
        self.setExpTimeFromCmd(cmd, doFinish=False)
        visit = self.actor.visitor.setOrGetVisit(cmd)

        slowMap = 'slowMap' in cmdKeys
        fastMap = 'fastMap' in cmdKeys

        if not (slowMap or fastMap):
            raise RuntimeError('slowMap or fastMap argument needs to be provided')

        # Switch from default no centroids to default do centroids
        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys

        day = time.strftime('%Y-%m-%d')
        if phi:
            cmd.inform(f'text="Build phi motor map AT ONCE for avoiding dots"')
            eng.setPhiMode()

            if slowMap:
                newXml = f'{day}-phi-slow.xml'
                cmd.inform(f'text="Slow motor map is {newXml}"')

            elif fastMap:
                newXml = f'{day}-phi-fast.xml'
                cmd.inform(f'text="Fast motor map is {newXml}"')

            eng.buildPhiMotorMaps(newXml, steps=stepsize, repeat=repeat, fast=fastMap,
                                  homed=False)

        elif theta:
            group = cmd.cmd.keywords['cobraGroup'].values[0]
            cmd.inform(f'text="Build theta motor map in groups for avoiding dots"')

            if slowMap:
                newXml = f'{day}-theta-slow.xml'
                cmd.inform(f'text="Slow motor map is {newXml}"')

            elif fastMap:
                newXml = f'{day}-theta-fast.xml'
                cmd.inform(f'text="Fast motor map is {newXml}"')

            eng.buildThetaMotorMaps(newXml, steps=stepsize, group=group, repeat=repeat,
                                    fast=fastMap, homed=False)

        cmd.finish(f'text="Motor map sequence finished"')

    def makeMotorMap(self, cmd):
        """ Making motor map. """
        cmdKeys = cmd.cmd.keywords

        # self._connect()
        repeat = cmd.cmd.keywords['repeat'].values[0]
        stepsize = cmd.cmd.keywords['stepsize'].values[0]
        # totalstep = cmd.cmd.keywords['totalsteps'].values[0]

        visit = self.actor.visitor.setOrGetVisit(cmd)

        forceMoveArg = 'forceMove' in cmdKeys
        if forceMoveArg is True:
            forceMove = True
        else:
            forceMove = False

        slowOnlyArg = 'slowOnly' in cmdKeys
        if slowOnlyArg is True:
            slowOnly = True
        else:
            slowOnly = False

        # limitOnTime=0.08

        delta = 0.1

        # Switch from default no centroids to default do centroids
        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys

        # print(self.goodIdx)
        if phi is True:
            eng.setPhiMode()
            steps = stepsize
            day = time.strftime('%Y-%m-%d')
            totalSteps = cmdKeys['totalsteps'].values[0] if 'totalsteps' in cmdKeys else 6000

            self.logger.info(f'Running PHI SLOW motor map.')
            newXml = f'{day}-phi-slow.xml'
            runDir, bad = eng.makePhiMotorMaps(
                newXml, steps=steps, totalSteps=totalSteps, repeat=repeat, fast=False)

            #self.xml = pathlib.Path(f'{runDir}/output/{newXml}')
            #self.cc.pfi.loadModel([self.xml])

            if slowOnly is False:
                self.logger.info(f'Running PHI Fast motor map.')
                newXml = f'{day}-phi-final.xml'
                runDir, bad = eng.makePhiMotorMaps(
                    newXml, steps=steps, totalSteps=totalSteps, repeat=repeat, fast=True)

        else:
            eng.setThetaMode()
            steps = stepsize
            day = time.strftime('%Y-%m-%d')

            if ('totalsteps' in cmdKeys) is False:
                totalstep = 10000
            else:
                totalstep = cmd.cmd.keywords['totalsteps'].values[0]

            self.logger.info(f'Running THETA SLOW motor map.')
            newXml = f'{day}-theta-slow.xml'
            runDir, bad = eng.makeThetaMotorMaps(
                newXml, totalSteps=totalstep, repeat=repeat, steps=steps, delta=delta, fast=False, force=forceMove)

            self.xml = pathlib.Path(f'{runDir}/output/{newXml}')
            self.cc.pfi.loadModel([self.xml])

            if slowOnly is False:
                self.logger.info(f'Running THETA FAST motor map.')
                newXml = f'{day}-theta-final.xml'
                runDir, bad = eng.makeThetaMotorMaps(
                    newXml, totalSteps=totalstep, repeat=repeat, steps=steps, delta=delta, fast=True, force=forceMove)

        cmd.finish(f'Motor map sequence finished')

    def _collectVersions(self):
        """Collect package version"""
        versions = collectVersions(['ics_cobraCharmer', 'ics_fpsActor', 'pfs_instdata', 'pfs_utils', 'datamodel'])
        try:
            mcsVersion = self.actor.models['mcs'].keyVarDict['version'].getValue()
        except ValueError:
            mcsVersion = None

        versions['ics_mcsActor'] = mcsVersion
        versions['moduleXml'] = self.xml
        versions['author'] = "fps"

        return versions

    def _makeDesignName(self, flavour, maskFile):
        """Construct pfsDesign name."""
        if not maskFile:
            return flavour

        _, maskFileName = os.path.split(os.path.splitext(maskFile)[0])
        return f'{flavour}-{maskFileName}'

    def _createHomeDesign(self, cmd):
        """Constructing home pfsDesign."""
        cmdKeys = cmd.cmd.keywords

        if 'theta' in cmdKeys:
            homingType = 'thetaHome'
        elif 'phi' in cmdKeys:
            homingType = 'phiHome'
        else:
            homingType = 'cobraHome'

        thetaEnable = homingType != 'phiHome'
        phiEnable = homingType != 'thetaHome'

        # Getting the index of commanded cobras.
        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        movingIdx = self.loadGoodIdx(maskFile)

        # Making or getting pfsDesign name.
        if 'designName' in cmdKeys:
            designName = cmdKeys['designName'].values[0]
        else:
            designName = self._makeDesignName(homingType, maskFile)

        thetaHome = targetValidation.thetaRange(self.cc.calibModel)
        phiHome = np.zeros_like(thetaHome)

        thetaAngles = thetaHome if thetaEnable else self.atThetas
        phiAngles = phiHome if phiEnable else self.atPhis

        if thetaAngles is None or phiAngles is None:
            cmd.fail('text="Cannot create HOME PfsDesign without cobra information.  Please go to home."')

        positions = self.cc.pfi.anglesToPositions(self.cc.allCobras, thetaAngles, phiAngles)
        versions = self._collectVersions()

        return pfsDesignUtils.createHomeDesign(self.cc.calibModel, positions, movingIdx,
                                               designName=designName,
                                               versions=versions)

    def createHomeDesign(self, cmd):
        """Generating and writing home pfsDesign."""
        pfsDesign = self._createHomeDesign(cmd)

        doWrite, fullPath = pfsDesignUtils.writeDesign(pfsDesign)
        if doWrite:
            cmd.inform(f'text="wrote {fullPath} to disk !"')

        cmd.finish(f'fpsDesignId=0x{pfsDesign.pfsDesignId:016x}')

    def createBlackDotDesign(self, cmd):
        """Generating and writing blackDots pfsDesign."""
        cmdKeys = cmd.cmd.keywords

        # Getting the index of commanded cobras.
        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        movingIdx = self.loadGoodIdx(maskFile)

        # Making or getting pfsDesign name.
        if 'designName' in cmdKeys:
            designName = cmdKeys['designName'].values[0]
        else:
            designName = self._makeDesignName('blackDots', maskFile)

        # Turned dots put every fibre in view of MCS, so the blind move can be measured.
        dotThetaOffset = cmdKeys['dotThetaOffset'].values[0] if 'dotThetaOffset' in cmdKeys else 0.0
        if dotThetaOffset:
            cmd.warn(f'text="black dots turned by {dotThetaOffset} deg about their cobra centres: '
                     f'not the real dots"')

        versions = self._collectVersions()
        pfsDesign = pfsDesignUtils.createBlackDotDesign(self.cc.calibModel, movingIdx,
                                                        designName=designName,
                                                        versions=versions,
                                                        dotThetaOffset=dotThetaOffset)
        doWrite, fullPath = pfsDesignUtils.writeDesign(pfsDesign)
        if doWrite:
            cmd.inform(f'text="wrote {fullPath} to disk !"')
        else:
            # The design id hashes the positions, not the header: a file already on disk can
            # hold these positions with another turn, or none, and is what gets converged on.
            onDisk = dotGeometry.dotThetaOffsetOf(
                pfsDesignUtils.readDesign(pfsDesign.pfsDesignId).header)
            if not np.isclose(onDisk, dotThetaOffset):
                cmd.fail(f'text="{fullPath} already exists with dots turned by {onDisk} deg, '
                         f'not {dotThetaOffset}: move it aside and retry"')
                return

        cmd.finish(f'fpsDesignId=0x{pfsDesign.pfsDesignId:016x}')

    def createDotConvergenceDesign(self, cmd):
        """Generate and write a pfsDesign targeting the dot-convergence starting positions.

        All cobras in movingIdx are set as BLACKSPOT targets with theta fixed at the
        dot-crossing angle and phi at the ramp start position (computed from
        dotGeometry.computePhiRamp). iic then calls moveToPfsDesign with this design,
        which handles the phi ramp + blind moves internally.
        """
        cmdKeys = cmd.cmd.keywords
        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        movingIdx = self.loadGoodIdx(maskFile)

        if 'designName' in cmdKeys:
            designName = cmdKeys['designName'].values[0]
        else:
            designName = self._makeDesignName('dotConvergence', maskFile)

        thetaDot, _phiCenter, _phiMin, _phiMax, _phiEnter, direction, _halfDot = \
            dotGeometry.computeDotAngles(self.cc)
        _phiInDot = dotGeometry.computePhiAtFraction(_phiCenter, _halfDot, direction,
                                                     dotGeometry.RAMP_LANDING_FRACTION)
        phiStart  = dotGeometry.computePhiStart(_phiInDot, direction)

        versions = self._collectVersions()
        pfsDesign = pfsDesignUtils.createDotConvergenceDesign(
            self.cc.calibModel, self.cc.pfi, self.cc.allCobras,
            thetaDot, phiStart, movingIdx,
            designName=designName, versions=versions)

        doWrite, fullPath = pfsDesignUtils.writeDesign(pfsDesign)
        if doWrite:
            cmd.inform(f'text="wrote {fullPath} to disk !"')

        cmd.finish(f'fpsDesignId=0x{pfsDesign.pfsDesignId:016x}')

    def createThetaPhiScanDesign(self, cmd):
        cmdKeys = cmd.cmd.keywords

        thetaAngle = cmdKeys['thetaAngle'].values[0]
        phiAngle = cmdKeys['phiAngle'].values[0]

        # Making or getting pfsDesign name.
        if 'designName' in cmdKeys:
            designName = cmdKeys['designName'].values[0]
        else:
            designName = f'thetaPhiScan_{thetaAngle:03d}_{phiAngle:03d}'

        cobras = self.cc.allCobras
        thetaAngles = (np.deg2rad(thetaAngle) - self.cc.pfi.calibModel.tht0) % (2 * np.pi)
        phiAngles = np.full_like(thetaAngles, np.deg2rad(phiAngle))

        positions = self.cc.pfi.anglesToPositions(cobras, thetaAngles, phiAngles)
        xy = np.vstack((np.real(positions), np.imag(positions))).T
        versions = self._collectVersions()

        pfsDesign = pfsDesignUtils.createPfsDesign(self.cc.calibModel, xy,
                                                   moveTargetType=TargetType.SCIENCE,
                                                   designName=designName,
                                                   versions=versions)

        doWrite, fullPath = pfsDesignUtils.writeDesign(pfsDesign)
        if doWrite:
            cmd.inform(f'text="wrote {fullPath} to disk !"')

        cmd.finish(f'fpsDesignId=0x{pfsDesign.pfsDesignId:016x}')

    def _exposeMcsAndUpdateAngles(self, cmd, expTime):
        """Take an MCS exposure and update the current cobra angles from measured positions.

        Sets the cobraCoach exposure time, triggers an MCS exposure via
        exposeAndExtractPositions (which also populates cobra_match in opdb),
        then converts the returned PFI positions to theta/phi angles via
        inverse kinematics. Updates both self.atThetas/self.atPhis and
        cobraCharmer's internal angle state via setCurrentAngles, so that
        any subsequent move starts from the correct measured position.

        Parameters
        ----------
        cmd : `actorcore.Command`
            Current command, used for logging.
        expTime : `float`
            MCS exposure time in seconds.
        """
        self._setExpTime(cmd, expTime=expTime)
        positions = self.cc.exposeAndExtractPositions()

        thetas, phis, _ = self.cc.pfi.positionsToAngles(self.cc.allCobras, positions)
        self.atThetas = thetas[:, 0]
        self.atPhis = phis[:, 0]

        self.cc.setCurrentAngles(self.cc.allCobras, thetaAngles=self.atThetas, phiAngles=self.atPhis)

    def _buildPfsConfigFromMcs(self, cmd, visit, designId):
        """Build, finalize and ingest a pfsConfig using the latest MCS cobra_match data.

        Reads the pfsDesign, assembles the base pfsConfig from gen2 keys, then
        calls the standard finalize/write/ingest pipeline. Intended to be called
        after an MCS exposure has been taken and cobra_match has been populated.

        Parameters
        ----------
        cmd : `actorcore.Command`
            Current command, used for keyword replies and logging.
        visit : `int`
            Current visit id, used to retrieve cobra_match data.
        designId : `int`
            pfsDesign identifier.
        """
        pfsDesign = pfsDesignUtils.readDesign(designId)
        pfsConfig = self.getPfsConfig(cmd, visit=visit, pfsDesign=pfsDesign)

        # A snapshot commands nothing, which is a fact worth recording rather than leaving
        # every cobra to read as "never asked".
        self._finalizeWriteIngestPfsConfig(pfsConfig, cmd=cmd,
                                           cobraCommand=pfsConfigUtils.cobraCommand())

        return pfsConfig

    def genPfsConfigFromMcs(self, cmd):
        cmdKeys = cmd.cmd.keywords

        designId = cmdKeys['designId'].values[0]
        expTime = cmdKeys['expTime'].values[0] if 'expTime' in cmdKeys else None
        visit = self.actor.visitor.setOrGetVisit(cmd)

        self._exposeMcsAndUpdateAngles(cmd, expTime)
        pfsConfig = self._buildPfsConfigFromMcs(cmd, visit=visit, designId=designId)
        cmd.finish(f'text="{pfsConfig.filename} successfully generated..."')

    def moveToHome(self, cmd):
        cmdKeys = cmd.cmd.keywords

        start = time.time()
        convergenceFailed = False
        pfsConfig = None

        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys
        noMCSexposure = 'noMCSexposure' in cmdKeys
        useMCS = not noMCSexposure
        designId = cmdKeys['designId'].values[0] if 'designId' in cmdKeys else None
        thetaCCW = 'thetaCCW' in cmdKeys

        self.setExpTimeFromCmd(cmd, doFinish=False)
        cmd.inform(f'text="Setting moveToHome noMCSexposure={noMCSexposure}"')

        # create or load design.
        if designId:
            cmd.inform(f'text="Reading Design = {designId}"')
            pfsDesign = pfsDesignUtils.readDesign(designId)
            cobraIndex = pfsDesignUtils.homeMaskFromDesign(pfsDesign)
            goodIdx = self.cc.goodIdx[np.isin(self.cc.goodIdx, cobraIndex)]
        else:
            cmd.inform(f'text="maskFile = {maskFile}"')
            # loading mask file and moving only cobra with bitMask==1
            goodIdx = self.loadGoodIdx(maskFile)
            pfsDesign = self._createHomeDesign(cmd)

        cmd.inform(f'text="Getting all avaliable cobra arms."')
        goodCobra = self.cc.allCobras[goodIdx]

        # Homing commands a subset, so the pfsConfig has to say which cobras it drove for
        # the same reason a convergence does.  It validates no targets, so nothing was
        # refused: zero, not NOT_SET, which would claim the file predates the column.
        homed = np.isin(np.arange(self.cc.nCobras), goodIdx)
        command = pfsConfigUtils.cobraCommand(home=homed)
        validationMask = np.zeros(self.cc.nCobras, dtype=np.int32)

        # Only grab a visit if we need one for the PFSC and pfsConfig files
        visit = self.actor.visitor.setOrGetVisit(cmd) if (useMCS or 'visit' in cmdKeys) else -1

        # Making base pfsConfig from design file, fetching additional keys from gen2.
        pfsConfig = self.getPfsConfig(cmd, visit=visit, pfsDesign=pfsDesign)

        # Deactivating both theta and phi.
        thetaEnable = phiEnable = False

        if phi:
            eng.setPhiMode()
            phiEnable = True

        elif theta:
            eng.setThetaMode()
            thetaEnable = True

        else:
            eng.setNormalMode()
            thetaEnable = phiEnable = True

        # Invalidating previous pfsConfig.
        cmd.inform(f'pfsConfig=0x{pfsDesign.pfsDesignId:016x},{visit},inProgress')

        # every cobra homed, both arms, theta to the side FIBER_REFERENCE is measured at, imaged: mcs may make
        # the frame the home reference (actorConfig['homeReference']['enabled'])
        fullHome = (self._homeReferenceConfig().get('enabled', False)
                    and useMCS and not self.cc.trajectoryMode and not self.cc.simMode
                    and thetaEnable and phiEnable and not thetaCCW
                    and np.array_equal(np.sort(goodIdx), np.sort(self.cc.goodIdx)))

        try:
            diff = self.cc.moveToHome(goodCobra, thetaEnable=thetaEnable, phiEnable=phiEnable,
                                      thetaCCW=thetaCCW, noMCS=noMCSexposure, homeReference=fullHome)

            if useMCS and thetaEnable and phiEnable and diff is not None:
                self.logger.info(f'Averaged position offset compared with cobra center = {np.mean(diff)}')

            thetaHome = targetValidation.thetaRange(self.cc.calibModel)

            if self.atThetas is None:
                self.atThetas = thetaHome.copy()
            if self.atPhis is None:
                self.atPhis = np.zeros(len(self.cc.allCobras))

            if phiEnable:
                self.atPhis[goodIdx] = 0
                cmd.inform(f'text="Setting phiAngle to the home position."')

            if thetaEnable:
                self.atThetas[goodIdx] = thetaHome[goodIdx]
                cmd.inform(f'text="Setting thetaAngle to the home position."')

            self.cc.setCurrentAngles(goodCobra, thetaAngles=self.atThetas[goodIdx], phiAngles=self.atPhis[goodIdx])

            if fullHome and self.refreshHomeReference(cmd) != self.cc.frameNum:
                cmd.warn(f'text="frame {self.cc.frameNum} is not the home reference: see mcs"')

        except Exception:
            convergenceFailed = True
            raise
        finally:
            eng.setNormalMode()
            # Only generate pfsConfigs if we take an image which needs them.
            if visit !=-1:
                pfsConfig.convergenceParams = dict(elapsedTime=round(time.time() - start, 3))
                self._finalizeWriteIngestPfsConfig(pfsConfig, cmd=cmd,
                                                   convergenceFailed=convergenceFailed,
                                                   validationMask=validationMask,
                                                   cobraCommand=command)

        cmd.finish(f'text="Moved all arms back to home"')

    def cobraAndDotRecenter(self, cmd):
        """
            Making a new XML using home position instead of rotational center
        """
        visit = self.actor.visitor.setOrGetVisit(cmd)

        daytag = time.strftime('%Y%m%d')
        newXml = eng.convertXML2(f'recenter_{daytag}.xml', homePhi=False)

        self.logger.info(f'Using new XML = {newXml} as default setting')
        self.xml = newXml

        self.cc.calibModel = pfiDesign.PFIDesign(pathlib.Path(self.xml))
        cmd.inform(f'text="Loading new XML file= {newXml}"')
        self.refreshHomeReference(cmd)

        self.logger.info(f'Loading conversion matrix for {self.cc.frameNum}')
        frameNum = self.cc.frameNum
        # Use this latest matrix as initial guess for automatic calculating.
        db = self.connectToDB(cmd)
        sql = f'''SELECT * from mcs_pfi_transformation 
            WHERE mcs_frame_id < {frameNum} ORDER BY mcs_frame_id DESC
            FETCH FIRST ROW ONLY
            '''
        transMatrix = db.fetch_query(sql)
        scale = transMatrix['x_scale'].values[0]
        xoffset = transMatrix['x_trans'].values[0]
        yoffset = transMatrix['y_trans'].values[0]
        # Always
        angle = -transMatrix['angle'].values[0]
        self.logger.info(f'Latest matrix = {xoffset} {yoffset} scale = {scale}, angle={angle}')

        # Loading FF from DB
        ff_f3c = self.nv.readFFConfig()['x'].values + self.nv.readFFConfig()['y'].values * 1j
        rx, ry = fpstool.projectFCtoPixel([ff_f3c.real, ff_f3c.imag], scale, angle, [xoffset, yoffset])

        # Load MCS data from DB
        self.logger.info(f'Load frame from DB')
        mcsData = self.nv.readCentroid(frameNum)

        target = np.array([rx, ry]).T.reshape((len(rx), 2))
        source = np.array([mcsData['centroidx'].values, mcsData['centroidy'].values]
                          ).T.reshape((len(mcsData['centroidx'].values), 2))

        match = fpstool.pointMatch(target, source)
        ff_mcs = match[:, 0] + match[:, 1] * 1j

        self.logger.info(f'Mapping DOT location using latest affine matrix')

        # afCoeff = cal.tranformAffine(ffpos, ff_mcs)
        ori = np.array([np.array([self.cc.calibModel.ffpos.real, self.cc.calibModel.ffpos.imag]).T])
        tar = np.array([np.array([ff_mcs.real, ff_mcs.imag]).T])
        # self.logger.info(f'{ori}')
        # self.logger.info(f'{tar}')
        afCoeff, inlier = cv2.estimateAffinePartial2D(np.array(ori), np.array(tar))

        afCor = cv2.transform(np.array(
            [np.array([self.cc.calibModel.dotpos.real, self.cc.calibModel.dotpos.imag]).T]), afCoeff)
        newDotPos = afCor[0]
        self.cc.calibModel.dotpos = newDotPos[:, 0] + newDotPos[:, 1] * 1j

        cmd.finish(f'text="New XML file {newXml} is generated."')

    def targetConverge(self, cmd):
        """ Making target convergence test. """
        cmdKeys = cmd.cmd.keywords
        runs = cmd.cmd.keywords['totalTargets'].values[0]
        maxsteps = cmd.cmd.keywords['maxsteps'].values[0]
        ontime = 'ontime' in cmdKeys
        speed = 'speed' in cmdKeys

        visit = self.actor.visitor.setOrGetVisit(cmd)

        eng.setNormalMode()
        self.logger.info(f'Moving cobra to home position')
        self.cc.moveToHome(self.cc.goodCobras, thetaEnable=True, phiEnable=True, thetaCCW=False)

        self.logger.info(f'Making transformation using home position')
        daytag = time.strftime('%Y%m%d')

        # We don't need to home phi again since there is a home sequence above.
        newXml = eng.convertXML2(f'{daytag}.xml', homePhi=False)

        self.logger.info(f'Using new XML = {newXml} as default setting')
        self.xml = newXml

        self.cc.loadModel(file=pathlib.Path(self.xml))
        # eng.setCobraCoach(self.cc)

        if ontime is True:
            self.logger.info(f'Run convergence test of {runs} targets with constant on-time')
            self.logger.info(f'Setting max step = {maxsteps}')
            eng.setConstantOntimeMode(maxSteps=maxsteps)

            targets, moves = eng.convergenceTest2(self.cc.goodIdx, runs=runs, thetaMargin=np.deg2rad(15.0),
                                                  phiMargin=np.deg2rad(15.0), thetaOffset=0,
                                                  phiAngle=(np.pi * 5 / 6, np.pi / 3, np.pi / 4),
                                                  tries=16, tolerance=0.2, threshold=20.0,
                                                  newDir=True, twoSteps=False)

        if speed is True:
            self.logger.info(f'Run convergence test of {runs} targets with constant speed')
            self.logger.info(f'Setting max step = {maxsteps}')

            mmTheta = np.load('/data/MCS/20210505_016/data/thetaOntimeMap.npy')
            mmThetaSlow = np.load('/data/MCS/20210505_017/data/thetaOntimeMap.npy')
            mmPhi = np.load('/data/MCS/20210506_013/data/phiOntimeMap.npy')
            mmPhiSlow = np.load('/data/MCS/20210506_014/data/phiOntimeMap.npy')

            self.logger.info(f'On-time maps loaded.')

            mmTheta = self._cleanAnomaly(mmTheta)
            mmThetaSlow = self._cleanAnomaly(mmThetaSlow)
            mmPhi = self._cleanAnomaly(mmPhi)
            mmPhiSlow = self._cleanAnomaly(mmPhiSlow)

            eng.setConstantSpeedMaps(mmTheta, mmPhi, mmThetaSlow, mmPhiSlow)

            eng.setConstantSpeedMode(maxSegments=int({maxsteps} / 100), maxSteps=100)

            self.logger.info(f'Setting maxstep = 100, nSeg = {int({maxsteps} / 100)}')
            targets, moves = eng.convergenceTest2(self.cc.goodIdx, runs=runs,
                                                  thetaMargin=np.deg2rad(15.0), phiMargin=np.deg2rad(15.0),
                                                  thetaOffset=0, phiAngle=(np.pi * 5 / 6, np.pi / 3, np.pi / 4),
                                                  tries=16, tolerance=0.2, threshold=20.0, newDir=True, twoSteps=False)

        cmd.finish(f'target convergece is finished')

    def angleConverge(self, cmd):
        """ Making comvergence test for a specific arm. """
        cmdKeys = cmd.cmd.keywords
        runs = cmd.cmd.keywords['angleTargets'].values[0]
        visit = self.actor.visitor.setOrGetVisit(cmd)

        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys

        if phi is True:
            self.logger.info(f'Run phi convergence test of {runs} targets')
            eng.setPhiMode()

            eng.phiConvergenceTest(self.cc.goodIdx, runs=runs, tries=12, fast=False, tolerance=0.1)
            cmd.finish(f'text="angleConverge of phi arm is finished"')
        else:
            self.logger.info(f'Run theta convergence test of {runs} targets')
            # eng.setThetaMode()
            eng.thetaConvergenceTest(self.cc.goodIdx, runs=runs, tries=12, fast=False, tolerance=0.1)
            cmd.finish(f'text="angleConverge of theta arm is finished"')

    def moveToThetaAngleFromOpenPhi(self, cmd):
        """ Move cobras to nominal safe position: thetas OUT, phis in.
        Assumes phi is at 60deg and that we know thetaPositions.
        """
        cmdKeys = cmd.cmd.keywords
        visit = self.actor.visitor.setOrGetVisit(cmd)

        angleList = np.load(f'/data/MCS/20210816_090/output/phiOpenAngle')

        cobraIdx = np.arange(2394)
        thetas = np.full(len(2394), 0.5 * np.pi)
        thetas[cobraIdx < 798] += np.pi * 2 / 3
        thetas[cobraIdx >= 1596] -= np.pi * 2 / 3
        thetas = thetas % (np.pi * 2)

        phiAngle = angleList
        tolerance = np.rad2deg(0.5)
        angle = (180.0 - phiAngle) / 2.0
        thetaAngles = np.full(len(self.allCobras), -angle, dtype='f4')
        thetaAngles[np.arange(0, self.nCobras, 2)] += 0
        thetaAngles[np.arange(1, self.nCobras, 2)] += 180

        dataPath, diffAngles, moves = eng.moveThetaAngles(self.cc.goodIdx, thetaAngles,
                                                          relative=False, local=True, tolerance=0.002, tries=12,
                                                          fast=False, newDir=True)

        cmd.finish(f'text="gotoSafeFromPhi60 is finished"')

    def movePhiForThetaOps(self, cmd):
        """ Move PHI to a certain angle to avoid DOT for theta MM. """
        bigAngle, smallAngle = 75, 30
        cmdKeys = cmd.cmd.keywords
        runDir = pathlib.Path(cmd.cmd.keywords['runDir'].values[0])

        newDot, rDot = fpstool.alignDotOnImage(runDir)

        arm = 'phi'
        centers = np.load(f'{runDir}/data/{arm}Center.npy')
        radius = np.load(f'{runDir}/data/{arm}Radius.npy')
        fw = np.load(f'{runDir}/data/{arm}FW.npy')

        self.logger.info(f'Total cobra arms = {self.cc.nCobras}, try angle {bigAngle}')
        angleList = np.zeros(self.cc.nCobras) + bigAngle
        L1, blockId = fpstool.checkPhiOpenAngle(centers, radius, fw, newDot, rDot, angleList)

        self.logger.info(f'Total {len(blockId)} arms are blocked by DOT, try abgle = {smallAngle} ')

        angleList[blockId] = 30
        L1, blockId = fpstool.checkPhiOpenAngle(centers, radius, fw, newDot, rDot, angleList)
        self.logger.info(f'Total {len(blockId)} arms are blocked by DOT')

        self.logger.info(f'Move phi to requested angle')

        # move phi to 60 degree for theta test
        dataPath, diffAngles, moves = eng.movePhiAngles(self.cc.goodIdx, np.deg2rad(angleList[self.cc.goodIdx]),
                                                        relative=False, local=True, tolerance=0.002,
                                                        tries=12, fast=False, newDir=True)

        self.logger.info(f'Data path : {dataPath}')

        np.save(f'{runDir}/output/phiOpenAngle', angleList)

        cmd.finish(f'text="PHI is opened at requested angle for theta MM operation!"')

    def movePhiToAngle(self, cmd):
        """ Making comvergence test for a specific arm. """
        cmdKeys = cmd.cmd.keywords
        angle = cmd.cmd.keywords['angle'].values[0]
        itr = cmd.cmd.keywords['iteration'].values[0]
        visit = self.actor.visitor.setOrGetVisit(cmd)

        if itr == 0:
            itr = 8

        self.logger.info(f'Move phi to angle = {angle}')

        # move phi to 60 degree for theta test
        dataPath, diffAngles, moves = eng.movePhiAngles(self.cc.goodIdx, np.deg2rad(angle),
                                                        relative=False, local=True, tolerance=0.002,
                                                        tries=itr, fast=False, newDir=True)

        self.logger.info(f'Data path : {dataPath}')
        cmd.finish(f'text="PHI is now at {angle} degrees!"')

    def movePhiForDots(self, cmd):
        """ Making a convergence test to a specified phi angle. """
        cmdKeys = cmd.cmd.keywords
        angle = cmd.cmd.keywords['angle'].values[0]
        itr = cmd.cmd.keywords['iteration'].values[0]
        visit = self.actor.visitor.setOrGetVisit(cmd)

        if itr == 0:
            itr = 8

        self.logger.info(f'Move phi to angle = {angle}')

        # move phi to certain degree for theta test
        eng.moveToPhiAngleForDot(self.cc.goodIdx, angle, tolerance=0.01,
                                 tries=12, homed=False, newDir=False, threshold=2.0, thetaMargin=np.deg2rad(15.0))

        cmd.finish(f'text="PHI is now at {angle} degrees!"')

    def moveToSafePosition(self, cmd):

        """ Move cobras to nominal safe position: thetas OUT, phis in.
        Assumes phi is at 60deg and that we know thetaPositions.
        """
        cmdKeys = cmd.cmd.keywords
        visit = self.actor.visitor.setOrGetVisit(cmd)
        tolerance = cmdKeys['tolerance'].values[0] if 'tolerance' in cmdKeys else 0.1
        phiAngle = cmdKeys['phiAngle'].values[0] if 'phiAngle' in cmdKeys else 80
        thetaAngle = cmdKeys['thetaAngle'].values[0] if 'thetaAngle' in cmdKeys else 60
        goHome = 'noHome' not in cmdKeys

        self.setExpTimeFromCmd(cmd, doFinish=False)

        thetas = np.full(len(self.cc.goodIdx), np.deg2rad(thetaAngle))
        phis = np.full(len(self.cc.goodIdx), np.deg2rad(phiAngle))

        cobras = self.cc.allCobras[self.cc.goodIdx]
        targets = self.cc.pfi.anglesToPositions(cobras, thetas, phis)

        self.cc.pfi.resetMotorScaling()
        # "homed" should be "goHome". Hack now here, fix there later.
        dataPath, thetas, phis, moves = eng.moveThetaPhi(self.cc.goodIdx, thetas, phis,
                                                         False, False, tolerance=tolerance,
                                                         tries=8, homed=goHome, newDir=True,
                                                         threshold=2.0, thetaMargin=np.deg2rad(15.0))

        # Save the moves for record.
        np.save(dataPath / 'targets', targets)
        np.save(dataPath / 'moves', moves)
        np.save(dataPath / 'thetas', thetas)
        np.save(dataPath / 'phis', phis)
        cmd.inform(f'text="Data of moves are saved to {dataPath}"')

        cmd.finish(f'text="moveToSafePosition is finished"')

    def motorOntimeSearch(self, cmd):
        """ FPS interface of searching the on time parameters for a specified motor speed """
        cmdKeys = cmd.cmd.keywords
        visit = self.actor.visitor.setOrGetVisit(cmd, doAutoVisit=True)

        # self._connect()

        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys

        if phi is True:
            day = time.strftime('%Y-%m-%d')
            newXml = f'{day}-phi_opt.xml'

            xml = eng.phiOnTimeSearch(newXml, speeds=(0.06, 0.12), steps=(500, 250), iteration=3, repeat=1)

            cmd.finish(f'text="motorOntimeSearch of phi arm is finished"')
        else:
            day = time.strftime('%Y-%m-%d')
            newXml = f'{day}-theta_opt.xml'
            xml = eng.thetaOnTimeSearch(newXml, speeds=(0.06, 0.12), steps=[1000, 500], iteration=3, repeat=1)
            self.logger.info(f'Theta on-time optimal XML = {xml}')
            cmd.finish(f'text="motorOntimeSearch of theta arm is finished"')

    def makeOntimeMap(self, cmd):
        """ Making on-time map. """
        cmdKeys = cmd.cmd.keywords
        visit = self.actor.visitor.setOrGetVisit(cmd, doAutoVisit=True)

        phi = 'phi' in cmdKeys
        theta = 'theta' in cmdKeys

        if phi is True:

            self.logger.info(f'Running phi fast on-time scan.')
            dataPath, ontimes, angles, speeds = eng.phiOntimeScan(speed=np.deg2rad(0.12),
                                                                  steps=10, totalSteps=6000, repeat=1, scaling=4.0)

            self.logger.info(f'Running phi slow on-time scan.')
            dataPath, ontimes, angles, speeds = eng.phiOntimeScan(speed=np.deg2rad(0.06),
                                                                  steps=20, totalSteps=9000, repeat=1, scaling=4.0)
        else:
            self.logger.info(f'Running theta fast on-time scan.')
            dataPath, ontimes, angles, speeds = eng.thetaOntimeScan(speed=np.deg2rad(0.12), steps=10,
                                                                    totalSteps=10000, repeat=1, scaling=3.0)

            self.logger.info(f'Running theta slow on-time scan.')
            dataPath, ontimes, angles, speeds = eng.thetaOntimeScan(speed=np.deg2rad(0.06), steps=20,
                                                                    totalSteps=15000, repeat=1, scaling=3.0,
                                                                    tolerance=np.deg2rad(3.0))

        cmd.finish(f'text="Motor on-time scan is finished."')

    def loadGoodIdx(self, maskFile):
        """Return cobraIndex that is flagged to be moved."""

        def loadMaskFile():
            """Just return cobra index where bitMask==1"""
            df = pd.read_csv(maskFile, index_col=0)
            doMoveCobraIds = df[df.bitMask.astype('bool')].cobraId.to_numpy()
            return doMoveCobraIds - 1

        # self.logger.info(f"loadGoodIdx maskfile = {maskFile}")

        # doMove = self.cc.goodIdx if maskFile is None else loadMaskFile()
        # doMove = self.cc.goodIdx if maskFile is None else self.logger.info(f"loadGoodIdx maskfile = {maskFile}")
        if maskFile is None:
            doMove = self.cc.goodIdx
        else:
            doMove = loadMaskFile()

        return self.cc.goodIdx[np.isin(self.cc.goodIdx, doMove)]

    def getPfsConfig(self, cmd, visit, pfsDesign):
        """Get pfsConfig from pfsDesign, adding additional gen2 keys."""
        cards = fits.getPfsConfigCards(self.actor, cmd, visit, expType='acquisition')
        versions = self._collectVersions()
        return pfsConfigUtils.pfsConfigFromDesign(pfsDesign, visit,
                                                  calibModel=self.cc.calibModel,
                                                  header=cards,
                                                  versions=versions)

    def moveToPfsDesign(self, cmd):
        """ Move cobras to a PFS design. """
        thetaMarginDeg = 15.0

        """
        Initialize the cobra control parameters. When moving to a design, these parameters need to be set.
        If the convergence sequence is not completed, the parameters may continue to increase.
        Therefore, it is necessary to reset the parameters.
        """
        self.cc.useScaling = True
        self.cc.maxSegments = 10
        self.cc.maxTotalSteps = 2000

        # The MCS keeps whichever method it was last left on, so a preceding sequence --
        # a motor map, an interrupted one -- can hand this convergence `previous`, under
        # which every spot is matched against the last frame instead of the target it was
        # sent to.  Claim it here rather than assume it.
        if not self.switchFMethod(cmd, 'target'):
            return
        self.refreshHomeReference(cmd)

        start = time.time()
        convergenceFailed = False
        cmdKeys = cmd.cmd.keywords

        designId = cmdKeys['designId'].values[0]
        expTime = cmdKeys['expTime'].values[0] if 'expTime' in cmdKeys else None
        maskFile = cmdKeys['maskFile'].values[0] if 'maskFile' in cmdKeys else None
        targetMaskFile = cmdKeys['targetMaskFile'].values[0] if 'targetMaskFile' in cmdKeys else None
        if targetMaskFile is not None and not os.path.isfile(targetMaskFile):
            cmd.fail(f'text="targetMaskFile {targetMaskFile} does not exist"')
            return
        iteration = cmdKeys['iteration'].values[0] if 'iteration' in cmdKeys else 12
        tolerance = cmdKeys['tolerance'].values[0] if 'tolerance' in cmdKeys else 0.01
        fastThreshold = cmdKeys['fastThreshold'].values[0] if 'fastThreshold' in cmdKeys else 99.9

        # Every dot cobra lands at dotLanding, the ramp's last row, and is pushed to
        # dotTarget; under noBlindMove it stays at the landing, which is then its target.
        noBlindMove = 'noBlindMove' in cmdKeys
        convergenceCfg = self._convergenceConfig()
        self._informDotConfig(cmd)
        try:
            dotLanding, dotTarget = dotMove.dotDepths(
                convergenceCfg,
                dotLanding=cmdKeys['dotLanding'].values[0] if 'dotLanding' in cmdKeys else None,
                dotTarget=cmdKeys['dotTarget'].values[0] if 'dotTarget' in cmdKeys else None,
                noBlindMove=noBlindMove)
            dotApproach, _ = dotMove.dotApproach(convergenceCfg)
        except ValueError as e:
            cmd.fail(f'text="{e}"')
            return
        maxInvalidScienceTargets = convergenceCfg.get('maxInvalidScienceTargets', 25)
        targetFallback = pfsConfigUtils.resolveTargetFallback(convergenceCfg)
        notConvergedDistanceThreshold = convergenceCfg.get('notConvergedDistanceThreshold', 0.05)
        notConvergedDistanceThreshold = max(notConvergedDistanceThreshold, 5 * tolerance)
        cmd.inform(f'text="useScaling={self.cc.useScaling}, '
                   f'dotPhiScaling={dotMove.DEFAULT_DOT_PHI_SCALING}, dotApproach={dotApproach}, '
                   f'dotLanding={dotLanding}, dotTarget={dotTarget}"')
        dotCalib = cmdKeys['dotCalib'].values[0] if 'dotCalib' in cmdKeys else None
        try:
            dotCalibId, dotGains = self._dotCalibration(cmd, dotCalib,
                                                        convergenceCfg.get('dotCalibration', False))
        except Exception as e:
            reason = str(e).replace('"', "'")
            cmd.fail(f'text="dotCalib: {reason}"')
            return
        aimLanding = 'aimLanding' in cmdKeys or convergenceCfg.get('dotLandingAim', False)
        tunedAt = {} if dotGains is None else dotGains.attrs.get('calibration', {})
        if tunedAt.get('dot_landing') is not None and (
                abs(tunedAt['dot_landing'] - dotLanding) > 1e-6
                or abs(tunedAt['dot_target'] - dotTarget) > 1e-6):
            cmd.warn(f'text="dotCalib: calibration {dotCalibId} was tuned at landing '
                     f'{tunedAt["dot_landing"]} target {tunedAt["dot_target"]}, this convergence '
                     f'lands at {dotLanding} and pushes to {dotTarget}"')

        shortExp = 'shortExpOff' not in cmdKeys
        twoSteps = 'twoStepsOff' not in cmdKeys
        goHome = 'goHome' in cmdKeys
        doTweak = 'noTweak' not in cmdKeys
        skipFiducialInterferenceCheck = 'skipFiducialInterferenceCheck' in cmdKeys
        # Proceed even when more science targets fail validation than the limit.
        allowMaskedCobras = 'allowMaskedCobras' in cmdKeys

        self._setExpTime(cmd, expTime=expTime)
        cmd.inform(f'text="Running moveToPfsDesign with tolerance={tolerance} iteration={iteration} "')
        cmd.inform(f'text="moveToPfsDesign with twoSteps={twoSteps} goHome={goHome}"')

        visit = self.actor.visitor.setOrGetVisit(cmd)

        # Loading pfsDesign file.
        pfsDesign = pfsDesignUtils.readDesign(designId)

        # making base pfsConfig from design file, fetching additional keys from gen2.
        pfsConfig = self.getPfsConfig(cmd, visit=visit, pfsDesign=pfsDesign)
        cmd.inform(f'pfsConfig=0x{designId:016x},{visit},Preparing')

        # A design built on turned dots (createBlackDotDesign dotThetaOffset=) is converged on
        # the same turned dots, and its pfsConfig says so.
        dotThetaOffset = dotGeometry.dotThetaOffsetOf(pfsDesign.header)
        if dotThetaOffset:
            pfsConfig.header[dotGeometry.DOT_THETA_OFFSET_CARD] = (dotThetaOffset,
                                                                   dotGeometry.DOT_THETA_OFFSET_COMMENT)
            cmd.warn(f'text="design dots turned by {dotThetaOffset} deg about their cobra centres: '
                     f'not the real dots"')

        if doTweak:
            # Last minute tweaking for proper motion / parallax ..
            cmd.inform(f'text="Tweaking designed targets position..."')
            tweakTargetPosition(pfsConfig)

        # ── validation ────────────────────────────────────────────────────────
        # Everything here is (nCobras,) and indexed by cobra index; subsetting is done
        # once, at the end, when the arrays are handed to the move.
        targets = pfsConfigUtils.makeTargetsArray(pfsConfig)
        isNan = np.isnan(targets)

        isScience = pfsConfigUtils.getCobraTargetMask(pfsConfig, pfsConfigUtils.SCIENCE_TARGET_TYPES)
        isBlackDot = pfsConfigUtils.getCobraTargetMask(pfsConfig, [TargetType.BLACKSPOT])
        isUnassigned = pfsConfigUtils.getCobraTargetMask(pfsConfig, [TargetType.UNASSIGNED])

        # A cobra carrying DCB, AFL, SUNSS or HOME means the design was built for another
        # purpose.  Refuse it: moving the remainder would half-execute somebody else's
        # design, and the caller cannot tell that from a normal convergence.
        accepted = pfsConfigUtils.getCobraTargetMask(pfsConfig, pfsConfigUtils.ACCEPTED_TARGET_TYPES)
        if not accepted.all():
            cmd.fail(f'text="{(~accepted).sum()} cobras carry a forbidden target type for convergence"')
            return

        flags = targetValidation.validateTargets(self.cc.calibModel, targets,
                                                 skipFiducialInterferenceCheck=skipFiducialInterferenceCheck)
        isInvalid = targetValidation.isInvalid(flags)

        # ── outcomes ──────────────────────────────────────────────────────────
        # Before the alert: a cobra that will never be commanded cannot make a design out
        # of spec, and 36 of the 42 broken ones read out of reach on any target.
        thetaRangeAll = targetValidation.thetaRange(self.cc.calibModel)
        mayMove = np.isin(np.arange(self.cc.nCobras), self.loadGoodIdx(maskFile))
        isBroken = np.zeros(self.cc.nCobras, dtype=bool)
        isBroken[self.cc.badIdx] = True
        # Only the cobras of targetMaskFile go to their design target; the others are parked.
        onTarget = np.ones(self.cc.nCobras, dtype=bool)
        if targetMaskFile is not None:
            onTarget = np.isin(np.arange(self.cc.nCobras), self.loadGoodIdx(targetMaskFile))
            if not (onTarget & mayMove).any():
                cmd.fail(f'text="targetMaskFile={targetMaskFile} selects no cobra that may move"')
                return
            cmd.inform(f'text="targetMaskFile={targetMaskFile}: {int((onTarget & mayMove).sum())} working '
                       f'cobras in it, {int((~onTarget & mayMove).sum())} others parked on their black dot"')

        # An isInvalid target is parked on its black dot rather than left wherever it
        # happens to be.  Drop `| isInvalid` here to go back to only explicit BLACKSPOT.
        toBlackDot = (isBlackDot | isUnassigned | isInvalid | ~onTarget) & mayMove
        toBlackDot, unsafe = dotMove.withoutInvalidTurnedDots(toBlackDot, isInvalid, dotThetaOffset)
        if unsafe.any():
            cmd.warn(f'text="{int(unsafe.sum())} cobras left out: their turned dot fails validation"')
        converge = isScience & onTarget & ~toBlackDot & mayMove

        # Before the gate, so a refused design still reports why it was refused.
        for diag in pfsConfigUtils.summariseByTargetType(pfsConfig, flags, converge, toBlackDot,
                                                         isBroken, ~mayMove & ~isBroken):
            cmd.inform(f'text="{diag}"')

        nBad = int((isInvalid & isScience & mayMove & onTarget).sum())
        if nBad > maxInvalidScienceTargets and not allowMaskedCobras:
            cmd.fail(f'text="{nBad} invalid science targets, above '
                     f'maxInvalidScienceTargets={maxInvalidScienceTargets}; design is out of spec"')
            return

        thetaSolution, phiSolution, _ = self.cc.pfi.positionsToAngles(self.cc.allCobras, targets)
        thetas, phis = thetaSolution[:, 0], phiSolution[:, 0]

        # Bump theta targets near the CW hard stop to their equivalent above 360.  The
        # margin is half the hard-stop overlap, so the result stays in [0, thetaRange].
        optMargin = (thetaRangeAll - 2 * np.pi) / 2
        thetas[thetas < optMargin] += np.pi * 2

        # Dot cobras follow a phi ramp into their black dot rather than going to the
        # design position.  buildSafeRamp returns (nCobras,) and (nIter, nCobras).
        dotGlobalIdx = np.flatnonzero(toBlackDot)
        # With aimLanding, a calibrated cobra's last row is commanded so that its landing
        # gain brings it to dotLanding.
        landingCommand = dotLanding
        landingAimed = np.zeros(self.cc.nCobras, dtype=bool)
        if aimLanding and dotGains is None and len(dotGlobalIdx):
            cmd.warn('text="dotLanding: no blind-move calibration to aim through; landings unaimed"')
        if aimLanding and dotGains is not None and len(dotGlobalIdx):
            try:
                landingCommand, landingAimed = dotMove.landingFractions(dotLanding, dotGains,
                                                                        self.cc.nCobras,
                                                                        approach=dotApproach)
            except Exception as e:
                reason = str(e).replace('"', "'")
                cmd.warn(f'text="dotLanding: calibration not applied ({reason}); unaimed"')
            aimedDots = landingAimed[dotGlobalIdx]
            commanded = np.median(landingCommand[dotGlobalIdx][aimedDots]) if aimedDots.any() else dotLanding
            cmd.inform(f'text="dotLanding: {int(aimedDots.sum())}/{len(dotGlobalIdx)} landings aimed '
                       f'through calibration {dotCalibId}, commanded depth median {commanded:.3f}"')
        thetaDot, phiStart, phiRamp, thetaRamp, dotGeom = dotGeometry.buildSafeRamp(
            self.cc, dotGlobalIdx, iteration, landingFraction=landingCommand,
            dotThetaOffset=dotThetaOffset, approachFraction=dotApproach)
        thetas[toBlackDot] = thetaDot[toBlackDot]
        phis[toBlackDot] = phiStart[toBlackDot]
        # Phi each ramp's last row, the landing, is commanded to.
        phiLandingCommand = phiStart + phiRamp[-1]

        # ── subset, once, here ────────────────────────────────────────────────
        # Above is (nCobras,); below, `commanded` is the mask and `commanded*` is an array
        # restricted to it, so the prefix alone states an array's width.  commandedIdx
        # exists only because the engineer API takes cobra ids where a mask would do.
        commanded = converge | toBlackDot
        commandedIdx = np.flatnonzero(commanded)
        commandedThetas = thetas[commanded]
        commandedPhis = phis[commanded]
        commandedTargets = targets[commanded]
        commandedToDot = toBlackDot[commanded]
        commandedPhiRamp = phiRamp[:, commanded]
        commandedThetaRamp = thetaRamp[:, commanded]
        commandedUnscaledPhi = dotMove.unscaledPhiRows(commandedToDot, iteration)

        # Drives FiberStatus in finalize(): a science fiber parked on a black dot is
        # commanded but not good, or the DRP extracts a deliberately dark fiber.
        validationMask = pfsConfigUtils.targetValidationMask(flags, isScience)
        command = pfsConfigUtils.cobraCommand(converge=converge, toBlackDot=toBlackDot)
        pfsConfig.convergenceParams = pfsConfigUtils.convergenceParams(
            targetFallback, notConvergedDistanceThreshold, skipFiducialInterferenceCheck,
            numIterations=iteration, requestedTolerance=tolerance)
        if len(dotGlobalIdx):
            pfsConfig.convergenceParams.update(dotLanding=dotLanding, dotTarget=dotTarget)

        # Nothing to command means the design is not one this command can act on -- every
        # target type unaccepted, or every cobra masked.  Say so: the engineer API takes
        # cobra ids, and an empty index array reaches numpy as float64 and raises
        # "arrays used as indices must be of integer type" several frames down.
        if not commanded.any():
            cmd.fail('text="no cobra to command: check the target types warned about above"')
            return

        # Here we start to deal with target table
        cmd.inform(f'text="Handling the cobra target table."')
        self.cc.trajectoryMode = True
        traj, moves = eng.createTrajectory(commandedIdx, commandedThetas, commandedPhis,
                                           tries=iteration, twoSteps=True, threshold=fastThreshold, timeStep=500)
        moves[:, 2]['position'] = commandedTargets

        cmd.inform(f'text="Reset the current angles for cobra arms."')
        self.cc.trajectoryMode = False
        thetaHome = targetValidation.thetaRange(self.cc.calibModel)

        if goHome:
            cmd.inform(f'text="Setting ThetaAngle = Home and phiAngle = 0."')
            self.cc.setCurrentAngles(self.cc.allCobras, thetaAngles=thetaHome, phiAngles=0)

            cobraTargetTable = najaVenator.CobraTargetTable(visit, iteration, self.cc.calibModel, designId, goHome=True)

        else:
            # Check if we have atThetas and atPhis. If not, we cannot proceed.
            if self.atThetas is None or self.atPhis is None:
                cmd.fail('text="Cannot move to PfsDesign without cobra information.  Please use goHome option."')
                return

            cmd.inform(f'text="Number of cobras = {len(commandedIdx)} '
                       f'Number of angles = {len(self.atThetas[commandedIdx])}."')
            self.cc.setCurrentAngles(self.cc.allCobras[commandedIdx],
                                     thetaAngles=self.atThetas[commandedIdx],
                                     phiAngles=self.atPhis[commandedIdx])

            cobraTargetTable = najaVenator.CobraTargetTable(visit, iteration, self.cc.calibModel, designId,
                                                            goHome=False)

        # Getting a new directory for this operation by running PFI connection using cobraCoach.
        # This operation will update dataDir for both PFI and camera.  So that we can keep information correctly.
        self.cc.connect(False)

        # Saving information for book keeping. First, getting path name for saving data.
        dataPath = pathlib.Path(self.cc.runManager.dataDir)

        # Save the solution flags for debugging and record.
        np.save(f'{dataPath}/validationFlags', flags)

        # Save the filtered targets for record. These are the targets that we will actually move to.
        np.save(f'{dataPath}/targets', commandedTargets)
        cmd.inform(f'text="Saving targets list to file {dataPath}/targets.npy."')

        # Every exclusion reason comes from the one validation, so the log cannot
        # disagree with the decision that was actually taken.
        filtering_records = []
        for idx in np.flatnonzero(~mayMove):
            filtering_records.append({'cobra_id': idx, 'step': 'mask file',
                                      'reason': 'excluded_by_mask_or_broken'})
        for idx in np.flatnonzero(toBlackDot):
            filtering_records.append({'cobra_id': idx, 'step': 'dot_cobra',
                                      'reason': 'blackspot_target' if onTarget[idx] else 'not_in_targetMaskFile'})
        logged = isInvalid | isUnassigned
        for bit, name in targetValidation.FLAG_NAMES.items():
            if bit == targetValidation.IN_OVERLAPPING_REGION:
                continue        # informational: set on nearly every cobra, not a defect
            for idx in np.flatnonzero(((flags & bit) != 0) & logged):
                filtering_records.append({'cobra_id': idx, 'step': 'validation',
                                          'reason': name.replace(' ', '_')})

        df_log = pd.DataFrame(filtering_records)
        df_log.to_csv(f'{dataPath}/cobra_filtering_log.csv', index=False)

        np.savez(f'{dataPath}/cobra_filtering.npz',
                 validation_flags=flags,
                 nan_targets=isNan,
                 converge=converge,
                 to_black_dot=toBlackDot,
                 do_not_move=~mayMove,
                 validation_mask=validationMask,
                 cobra_command=command,
                 final_moving_cobras=commandedIdx)

        cmd.inform(f'text="Saved filtering data: {len(filtering_records)} exclusions logged"')

        cmd.inform(f'text="Reset the motor scaling factor."')
        self.cc.pfi.resetMotorScaling(self.cc.allCobras)

        # Pre-compute per-iteration commanded target positions from geometry.
        # Done here — before any movement — so MCS can use the table for cobra identification.
        commandedThetaSchedule, commandedPhiSchedule = dotGeometry.buildCommandedAngle(
            commandedThetas, commandedPhis, commandedPhiRamp, commandedThetaRamp)
        commandedTargetPositions = np.zeros((len(commandedIdx), iteration), dtype=complex)
        commandedCobras = self.cc.allCobras[commandedIdx]
        for j in range(iteration):
            commandedTargetPositions[:, j] = self.cc.pfi.anglesToPositions(commandedCobras,
                                                                   commandedThetaSchedule[j],
                                                                   commandedPhiSchedule[j])
        cobraTargetTable.makeTargetTableFromTargetPositions(commandedTargetPositions, self.cc, commandedIdx)
        cobraTargetTable.writeTargetTable()

        # Invalidating previous pfsConfig.
        cmd.inform(f'pfsConfig=0x{pfsDesign.pfsDesignId:016x},{visit},inProgress')

        # Drop any previous visit's scan state up front: if this convergence
        # raises, moveToDotByFlux must not blind-move on stale indices.
        self.dotTracker = self.dotCobras = self.dotRun = None

        # the dots are fixed to the plate, the sky targets are in the frame the cobras are measured in
        toDot = np.zeros(self.cc.nCobras, bool)
        toDot[commandedIdx[commandedToDot]] = True
        self.setPlateCorrection(cmd, cobras=toDot)

        try:
            if twoSteps:
                moves = np.zeros((1, len(commandedIdx), iteration), dtype=eng.moveDtype)
                commandedThetaRange = thetaRangeAll[commandedIdx]

                # limit phi angle for first two tries
                commandedLimitPhi = np.pi / 3 - self.cc.calibModel.phiIn[commandedIdx] - np.pi
                commandedThetasVia = np.copy(commandedThetas)
                commandedPhisVia = np.copy(commandedPhis)
                for c in range(len(commandedIdx)):
                    if commandedToDot[c]:
                        continue
                    if commandedPhis[c] > commandedLimitPhi[c]:
                        commandedPhisVia[c] = commandedLimitPhi[c]
                        commandedThetasVia[c] = commandedThetas[c] + (commandedPhis[c] - commandedLimitPhi[c]) / 2
                        if commandedThetasVia[c] > commandedThetaRange[c]:
                            commandedThetasVia[c] = commandedThetaRange[c]

                _useScaling, _maxSegments, _maxTotalSteps = self.cc.useScaling, self.cc.maxSegments, self.cc.maxTotalSteps
                _expTime = self.cc.expTime
                self.cc.useScaling, self.cc.maxSegments, self.cc.maxTotalSteps = False, _maxSegments * 2, _maxTotalSteps * 2
                cmd.inform(
                    f'text="useScaling={self.cc.useScaling}, maxSegments={self.cc.maxSegments}, maxTotalSteps={self.cc.maxTotalSteps}"')

                if shortExp:
                    self._setExpTime(cmd, expTime=0.8)

                cmd.inform(f'text="Cobra goHome is set to be {goHome}"')
                # INSTRM-2976: fast motor map disabled in the two-step convergence
                dataPath, atThetas, atPhis, moves[0, :, :2] = \
                    eng.moveThetaPhi(commandedIdx, commandedThetasVia, commandedPhisVia,
                                     relative=False, local=True, tolerance=tolerance,
                                     tries=2, homed=goHome, newDir=False, thetaFast=False, phiFast=False,
                                     threshold=fastThreshold, thetaMargin=np.deg2rad(thetaMarginDeg),
                                     phiRamp=commandedPhiRamp[:2], thetaRamp=commandedThetaRamp[:2],
                                     unscaledPhi=commandedUnscaledPhi[:2])

                self._setExpTime(cmd, expTime=_expTime)
                self.cc.useScaling, self.cc.maxSegments, self.cc.maxTotalSteps = _useScaling, _maxSegments, _maxTotalSteps
                cmd.inform(
                    f'text="useScaling={self.cc.useScaling}, maxSegments={self.cc.maxSegments}, maxTotalSteps={self.cc.maxTotalSteps}"')

                dataPath, atThetas, atPhis, moves[0, :, 2:] = \
                    eng.moveThetaPhi(commandedIdx, commandedThetas, commandedPhis,
                                     relative=False, local=True,
                                     tolerance=tolerance,
                                     tries=iteration - 2,
                                     homed=False,
                                     newDir=False, thetaFast=False, phiFast=False, threshold=fastThreshold,
                                     thetaMargin=np.deg2rad(thetaMarginDeg),
                                     phiRamp=commandedPhiRamp[2:], thetaRamp=commandedThetaRamp[2:],
                                     unscaledPhi=commandedUnscaledPhi[2:],
                                     )

            else:
                dataPath, atThetas, atPhis, moves = eng.moveThetaPhi(commandedIdx, commandedThetas, commandedPhis,
                                                                     relative=False, local=True, tolerance=tolerance,
                                                                     tries=iteration, homed=goHome, newDir=False,
                                                                     thetaFast=False, phiFast=False,
                                                                     threshold=fastThreshold,
                                                                     thetaMargin=np.deg2rad(thetaMarginDeg),
                                                                     phiRamp=commandedPhiRamp,
                                                                     thetaRamp=commandedThetaRamp,
                                                                     unscaledPhi=commandedUnscaledPhi,
                                                                     )
            self.atThetas = atThetas
            self.atPhis = atPhis

            # Saving moves array
            np.save(dataPath / 'moves', moves)

            # INSTRM-2977: persist what the adaptive on-time loop learned, before the
            # next convergence resets it to 1.0 and the correction is lost.
            motorScales.saveMotorScales(self.cc, dataPath, cmd=cmd)

            # The blind move reads the run directory, so it comes after that write.
            if len(dotGlobalIdx):
                # On turned dots the fibre stays in view: read the last iteration as unseen, as
                # behind a real dot, and push every dot cobra rather than only the lost ones.
                self.dotRun = dict(landingFraction=dotLanding, approachFraction=dotApproach,
                                   dotThetaOffset=dotThetaOffset,
                                   goHome=goHome, dataDir=self.cc.runManager.dataDir,
                                   theta=thetaDot.copy(), phiLandingCommand=phiLandingCommand,
                                   calibId=dotCalibId)
                self.dotTracker, self.dotCobras = dotMove.makeTracker(
                    self.cc, cmd=cmd, blindIterations=1 if dotThetaOffset else 0, gains=dotGains)

                if noBlindMove:
                    cmd.inform('text="blindMove: skipped; the fleet stays at the ramp '
                               'landing depth"')
                # Without a tracker (an unreadable run directory) nothing sizes the push.
                elif self.dotTracker is not None:
                    dotMove.blindMoveToDots(self.cc, self.dotTracker, self.dotCobras,
                                            cmd=cmd, targetFraction=dotTarget,
                                            requireHidden=not dotThetaOffset,
                                            dotThetaOffset=dotThetaOffset)
                # Recorded only if the calibration moved at least one cobra: its landing
                # aimed, or its push sized with calibrated gains.
                push = None if self.dotTracker is None else self.dotTracker.lastPush
                pushAimed = push is not None and bool(push.calibrated.any())
                if dotCalibId is not None and (pushAimed or landingAimed[dotGlobalIdx].any()):
                    pfsConfig.convergenceParams['blindMoveCalibId'] = dotCalibId
                    # The push is open loop; this frame is the only look at what it did,
                    # and a cobra that reappears is the strongest sign it overshot.
                    # self.cc.exposeAndExtractPositions()

        except Exception:
            convergenceFailed = True
            raise

        finally:
            self.recordPlateTransform(cmd, visit)
            self.clearPlateCorrection()
            pfsConfig.convergenceParams['elapsedTime'] = round(time.time() - start, 3)
            self._finalizeWriteIngestPfsConfig(pfsConfig, cmd=cmd,
                                               convergenceFailed=convergenceFailed,
                                               notConvergedDistanceThreshold=notConvergedDistanceThreshold,
                                               validationMask=validationMask,
                                               cobraCommand=command)

        cmd.finish(f'text="We are at design position in {round(time.time() - start, 3)} seconds."')

    def _finalizeWriteIngestPfsConfig(self, pfsConfig, cmd,
                                      convergenceFailed=False, notConvergedDistanceThreshold=None,
                                      validationMask=None, cobraCommand=None):
        """Finalize pfsConfig, write to disk, ingest into opdb, and generate pfsConfig keyword."""
        atThetas = None if convergenceFailed else self.atThetas
        atPhis = None if convergenceFailed else self.atPhis
        cmd = cmd if cmd.isAlive() else self.actor.bcast
        try:
            maxIteration = pfsConfigUtils.finalize(pfsConfig,
                                                   finalIteration=self.actor.visitor.frameSeq - 1,
                                                   notConvergedDistanceThreshold=notConvergedDistanceThreshold,
                                                   validationMask=validationMask,
                                                   cobraCommand=cobraCommand,
                                                   atThetas=atThetas, atPhis=atPhis,
                                                   convergenceFailed=convergenceFailed)
        except Exception as e:
            if convergenceFailed:
                cmd.warn(f'text="pfsConfigUtils.finalize failed with: {e}"')
                return
            raise

        # So far so good.
        cmd.inform('text="pfsConfig updated successfully."')

        # write pfsConfig to disk.
        if not self.cc.simMode:
            pfsConfigUtils.writePfsConfig(pfsConfig, cmd=cmd)
        else:
            cmd.warn('text="in simulation mode so not writing pfsConfig file"')

        pfsConfigUtils.ingestPfsConfig(
            pfsConfig,
            allocated_at="now",
            cmd=cmd)

        cmd.inform(f'pfsConfig=0x{pfsConfig.pfsDesignId:016x},{pfsConfig.visit0},Done')

        return maxIteration

        cmd.finish('text="cobraMoveAngles completed"')

    def moveToDotByFlux(self, cmd):
        """Open-loop scan of dot cobras across the black dot for flat-field flux mapping.

        Called iteratively by iic, one SPS flat between each call.  moveToPfsDesign hands off
        ``self.dotTracker`` (where every dot cobra is estimated to be).  Each call records
        the latest SPS flux, then calls blindMoveToDots to
        walk every *hidden* dot cobra one ``dFraction`` (0.05) deeper across the dot — bounded,
        motor-calibrated (fitPhiSpeed), phiFast=False (slow map), pure-FPGA moveSteps, no MCS.  Never
        reverses, and stops at `dotGeometry.DEPTH_CAP` for gain 1, which a cobra of push gain
        g below 1 reaches before the dot centre if it started shallower than about
        (0.5 - 0.9 g) / (1 - g); the flux-vs-depth minimum (dot centre) is analysed offline.

        Command keyword
        ---------------
        nRemaining : int (default 1)
            Remaining calls including this one.  Pass 0 for the final call: record flux,
            take no step, release the state.
        """
        from pfs.utils.database import opdb
        from ics.fpsActor.utils import dotGeometry

        cmdKeys = cmd.cmd.keywords
        nRemaining = cmdKeys['nRemaining'].values[0] if 'nRemaining' in cmdKeys else 1
        # A scan steps the whole fleet so the obscuration curve is sampled at every
        # depth; a sequence that only has to hide steps whichever cobras the flux says
        # are still lit, and leaves the rest where they are.
        sweep = 'sweep' in cmdKeys

        if self.dotTracker is None:
            cmd.fail('text="moveToDotByFlux: no dot-scan state - run moveToPfsDesign on a '
                     'BLACKSPOT (dot) design first"')
            return

        spsVisit = None
        stillLit = None
        try:
            db = opdb.OpDB()
            spsVisit = int(db.query_scalar('SELECT MAX(pfs_visit_id) FROM sps_visit'))
            # flux_ratio_norm is the hide ratio corrected by the lamp factor, which is
            # the column the scan is reduced on; a zero count means it is arriving
            # unwritten, not that the cobras were not measured.
            fluxDf = db.query_dataframe(
                f'SELECT cobra_id, flux_ratio_norm FROM dot_roach_flux '
                f'WHERE pfs_visit_id = {spsVisit}')
            nFlux = 0 if fluxDf.empty else int(np.isfinite(fluxDf.flux_ratio_norm.to_numpy()).sum())
            cmd.inform(f'text="dotScan flat: spsVisit={spsVisit} nFlux={nFlux}"')
            if not sweep:
                stillLit = dotMove.litFromFlux(fluxDf, len(self.cc.allCobras))
                cmd.inform(f'text="dotScan: {int(stillLit.sum())} cobras above '
                           f'{dotMove.HIDDEN_FLUX} residual flux"')
        except Exception as e:
            cmd.warn(f'text="dotScan: flux read failed ({e}); continuing scan"')

        # Where the cobras were for the flat just read, before anything moves them on.
        if spsVisit is None:
            cmd.warn('text="dotScan: no visit for this flat, so its depth is not '
                     'recorded and it cannot be reduced"')
        else:
            dotMove.recordDepths(self.cc, self.dotTracker, self.dotCobras, spsVisit,
                                 cmd=cmd)

        # Without flux there is nothing to select on, so a hiding sequence has to stop
        # rather than step blind on every cobra including the ones already in place.
        if not sweep and stillLit is None:
            cmd.warn('text="dotScan: no flux to select on; not stepping"')
        elif nRemaining > 0:
            dotMove.blindMoveToDots(self.cc, self.dotTracker, self.dotCobras, cmd=cmd,
                                    deltaFraction=dotMove.SCAN_STEP_FRACTION,
                                    stillLit=stillLit)

        if nRemaining == 0:
            # release for the next dotRoach sequence
            self.dotTracker = self.dotCobras = self.dotRun = None

        cmd.finish('text="moveToDotByFlux done"')

    def loadDotScales(self, cmd):
        """Load step scaling just for the dot traversal loop. """

        cmdKeys = cmd.cmd.keywords
        filename = cmdKeys['filename'].values[0] if 'filname' in cmdKeys else None

        cobras = self.cc.allCobras
        self.dotScales = np.ones(len(cobras))

        if filename is not None:
            scaling = pd.read_csv(filename)
            for i_i, phiScale in enumerate(scaling.itertuples()):
                cobraIdx = phiScale.cobra_id - 1
                self.dotScales[cobraIdx] = phiScale.scale

        cmd.finish(f'text="loaded {(self.dotScales != 0).sum()} phi scales"')

    def updateDotLoop(self, cmd):
        """ Move phi motors by a number of steps scaled by our internal dot scaling"""
        cmdKeys = cmd.cmd.keywords
        filename = cmdKeys['filename'].values[0]
        stepsPerMove = cmdKeys['stepsPerMove'].values[0]
        noMove = 'noMove' in cmdKeys

        cobras = self.cc.allCobras
        goodCobras = self.cc.goodIdx

        thetaSteps = np.zeros(len(cobras), dtype='i4')
        phiSteps = np.zeros(len(cobras), dtype='i4')

        moves = pd.read_csv(filename)
        allVisits = moves.visit.unique()
        lastVisit = np.sort(allVisits)[-1]
        cmd.inform(f'text="using dot mask for visit={lastVisit}, {len(goodCobras)} good cobras {goodCobras[:5]}"')
        for r_i, r in enumerate(moves[moves.visit == lastVisit].itertuples()):
            cobraIdx = r.cobraId - 1
            if r.keepMoving and cobraIdx in goodCobras:
                phiSteps[cobraIdx] = stepsPerMove * self.dotScales[cobraIdx]
                self.logger.info(f"{r_i} {r.cobraId} {phiSteps[cobraIdx]}")

        cmd.inform(f'text="moving={not noMove} {(phiSteps != 0).sum()} phi motors approx {stepsPerMove} steps')
        if not noMove:
            self.cc.pfi.moveSteps(cobras, thetaSteps, phiSteps, thetaFast=False, phiFast=False)

        cmd.finish(f'text="dot move done"')

    def testDotMove(self, cmd):
        """ Move phi motors by a number of steps scaled by our internal dot scaling"""
        cmdKeys = cmd.cmd.keywords
        stepsPerMove = cmdKeys['stepsPerMove'].values[0]

        cobras = self.cc.allCobras
        goodCobras = self.cc.goodCobras

        thetaSteps = np.zeros(len(cobras), dtype='i4')
        phiSteps = np.zeros(len(cobras), dtype='i4')

        for cobraIdx in range(len(cobras)):
            if cobraIdx + 1 not in goodCobras:
                phiSteps[cobraIdx] = stepsPerMove * self.dotScales[cobraIdx]
        self.logger.info("moving phi steps:", phiSteps)
        cmd.inform(f'text="moving {(phiSteps != 0).sum()} phi motors approx {stepsPerMove} steps')

        self.cc.pfi.moveSteps(cobras, thetaSteps, phiSteps, thetaFast=False, phiFast=False)
        self.testIteration(cmd, doFinish=False)
        cmd.finish(f'text="dot move done"')

    def calculateBoresight(self, cmd):
        """Measure the rotation centre from MCS frames taken at different rotator angles.

        `frameIds` lists the frames, two or more from any visits. The measurement is recorded
        under the visit of the first frame, with the frames it used.
        """
        cmdKeys = cmd.cmd.keywords
        frameIds = [int(frameId) for frameId in cmdKeys['frameIds'].values]

        if len(frameIds) < 2:
            raise ValueError(f'the boresight needs two frames, got {frameIds}')

        if 'writeToDB' in cmdKeys:
            writeToDB = True
        else:
            writeToDB = False

        cmd.inform(f'text="Write to DB is set to {writeToDB}."')

        pfsVisitId = frameIds[0] // 100

        # the routine will calculate the value and write to db
        db = self.connectToDB(cmd)
        boresightMeasure.calcBoresight(cmd, db, frameIds, pfsVisitId, writeToDB = writeToDB)

        cmd.finish(f'text="Boresight calculation is finished."')
