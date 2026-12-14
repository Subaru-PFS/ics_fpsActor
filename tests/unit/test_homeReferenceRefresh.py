"""FpsCmd.refreshHomeReference against a stand-in actor and database."""
import pathlib
import types

import numpy as np
import pandas as pd

from ics.fpsActor.Commands.FpsCmd import FpsCmd


class Cmd:
    def __init__(self):
        self.informs, self.warns = [], []

    def inform(self, text):
        self.informs.append(text)

    def warn(self, text):
        self.warns.append(text)


class Db:
    def __init__(self, takenAt, latest=None):
        self.takenAt, self.latest = takenAt, latest

    def query_scalar(self, sql, params=None):
        return self.latest

    def query_dataframe(self, sql, params=None):
        if 'mcs_home_reference' in sql:
            if self.takenAt is None:
                return pd.DataFrame(columns=['mcs_frame_id', 'poly_order', 'coeff_x', 'coeff_y', 'taken_at'])
            identity = dict(coeff_x=[[0., 0., 200., 0., 0., 0.]], coeff_y=[[0., 200., 0., 0., 0., 0.]])
            return pd.DataFrame(dict(mcs_frame_id=[1234500], poly_order=[2], taken_at=[self.takenAt], **identity))
        return pd.DataFrame(dict(cobra_id=[2], x=[1.0], y=[2.0]))


def model(name):
    n = 3
    return types.SimpleNamespace(
        nCobras=n, status=np.array([1, 0, 1], dtype='u2'), COBRA_OK_MASK=1, COBRA_INVISIBLE_MASK=2,
        centers=np.zeros(n, dtype=complex), L1=np.full(n, 2.4), L2=np.full(n, 2.4),
        fiberReference=np.zeros(n, dtype=complex), hasFiberReference=np.ones(n, dtype=bool),
        geoCenters=np.full(n, np.nan + 0j), hasGeomCenter=np.zeros(n, dtype=bool),
        modelInfo={pathlib.Path(f'/x/{name}.xml'): {}})


def fps(takenAt, maxAgeDays=None, latest=None):
    """A stand-in fps whose database has a reference taken at `takenAt` and a latest frame at `latest`."""
    config = {} if maxAgeDays is None else dict(homeReference=dict(maxAgeDays=maxAgeDays))
    latest = takenAt if latest is None else latest
    self = types.SimpleNamespace(homeReference=None, cc=types.SimpleNamespace(calibModel=model('ALL_a')),
                                 connectToDB=lambda cmd: Db(takenAt, latest),
                                 actor=types.SimpleNamespace(actorConfig=config))
    self._homeReferenceConfig = lambda: FpsCmd._homeReferenceConfig(self)
    return self


T0 = pd.Timestamp('2026-12-09 13:25:32')


def testNoReference():
    cmd = Cmd()
    assert FpsCmd.refreshHomeReference(fps(None), cmd) is None
    assert cmd.warns == ['text="no home reference for ALL_a"']


def testRecentReference():
    cmd, self = Cmd(), fps(T0, latest=T0 + pd.Timedelta(hours=2))
    assert FpsCmd.refreshHomeReference(self, cmd) == 1234500
    assert cmd.warns == [] and 'frame 1234500, 0 days 02:00:00 old' in cmd.informs[0]
    assert self.homeReference.parkedPositions()[1] == 1 + 2j


def testOldReferenceWarns():
    cmd = Cmd()
    assert FpsCmd.refreshHomeReference(fps(T0, maxAgeDays=1, latest=T0 + pd.Timedelta(days=3)), cmd) == 1234500
    assert len(cmd.warns) == 1 and 'frame 1234500' in cmd.warns[0]


def testNewModelNewReference():
    cmd, self = Cmd(), fps(T0)
    FpsCmd.refreshHomeReference(self, cmd)
    first = self.homeReference
    FpsCmd.refreshHomeReference(self, cmd)
    assert self.homeReference is first
    self.cc.calibModel = model('ALL_b')
    FpsCmd.refreshHomeReference(self, cmd)
    assert self.homeReference is not first and self.homeReference.name == 'ALL_b'


def testAgeNotKnownOnlyWarns():
    """A taken_at that cannot be compared gives a warning, not an exception."""
    cmd = Cmd()
    assert FpsCmd.refreshHomeReference(fps(T0, latest=pd.Timestamp('2026-12-09', tz='UTC')), cmd) == 1234500
    assert len(cmd.warns) == 1 and 'age not known' in cmd.warns[0]


def testPlateCorrectionSwitch():
    """The plate transform is set only when recorded, with anchors and a home reference; it corrects the cobras
    asked for only when applied; it is cleared."""
    sentinel = object()
    toDot = np.array([False, True, False])
    cases = ((dict(record=False, anchors=[2]), T0, None, ''),
             (dict(anchors=[]), T0, None, ''),
             (dict(anchors=[2]), None, None, 'no home reference'),
             (dict(anchors=[1]), T0, None, 'working cobras'),
             (dict(anchors=[2]), T0, [False] * 3, ''),
             (dict(anchors=[2], apply=True), T0, toDot, ''),
             (dict(anchors=2), T0, None, 'no plate transform'))
    for config, takenAt, expected, warning in cases:
        cmd = Cmd()
        self = fps(takenAt)
        self.actor.actorConfig['plateTransform'] = config
        self.cc.plateCorrection = sentinel
        self.cc.nCobras = 3
        self.clearPlateCorrection = lambda self=self: FpsCmd.clearPlateCorrection(self)
        self._plateConfig = lambda self=self: FpsCmd._plateConfig(self)
        self._setPlateCorrection = lambda cmd, cobras, self=self: FpsCmd._setPlateCorrection(self, cmd, cobras)
        FpsCmd.refreshHomeReference(self, Cmd())
        FpsCmd.setPlateCorrection(self, cmd, toDot)
        assert (warning in cmd.warns[-1]) if warning else not [w for w in cmd.warns if 'plate' in w]
        if expected is None:
            assert self.cc.plateCorrection is None
        else:
            np.testing.assert_array_equal(self.cc.plateCorrection.cobras, expected)
            assert self.cc.plateCorrection.apply == bool(config.get('apply', False))
            FpsCmd.clearPlateCorrection(self)
            assert self.cc.plateCorrection is None


def testRecordPlateTransform():
    """The convergence's row is written once it has one; a failure to write only warns."""
    class Db:
        def __init__(self, fail=False):
            self.rows, self.fail = [], fail

        def insert_kw(self, table, **row):
            if self.fail:
                raise RuntimeError('relation "plate_transform" does not exist')
            self.rows.append((table, row))

    row = dict(failure=None, method='poly2')
    plate = types.SimpleNamespace(row=lambda visit: dict(row, pfs_visit_id=visit), source='poly2 on 3 of 3 frames')
    for p, fail, written, warned in ((None, False, 0, False), (plate, False, 1, False), (plate, True, 0, True),
                                     (types.SimpleNamespace(row=lambda visit: None, source=''), False, 0, False)):
        cmd, db = Cmd(), Db(fail)
        self = types.SimpleNamespace(cc=types.SimpleNamespace(plateCorrection=p), connectToDB=lambda cmd: db)
        FpsCmd.recordPlateTransform(self, cmd, 123456)
        assert len(db.rows) == written and bool(cmd.warns) == warned
        assert all(w.count('"') == 2 for w in cmd.warns)
        if written:
            assert db.rows[0] == ('plate_transform', dict(row, pfs_visit_id=123456))
