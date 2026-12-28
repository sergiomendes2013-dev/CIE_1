"""Functional and information-boundary checks for the observer experiment."""
import copy
import hashlib
from pathlib import Path
import numpy as np
from experiment import OperatingCase, Treatment, environment, simulate
from assimilation import AssimilatingTwin, SmoothedAssimilatingTwin, WeeklyUseTwin
from smoothing import SmoothedTwin
from factory import Parameters, Factory, Sensors, Snapshot
from measurement_ablation import ScopedSensors

def check():
    for life in [5,10]:
        for architecture in ['MRP','Hybrid']:
            for sync in ['daily','weekly']:
                case=OperatingCase(1,.5,life,.95,.12)
                hidden=environment(case,799001,84)
                treatment=Treatment(architecture,'expiry_heuristic',sync,.15)
                config={'coverage_days':4.1,'measurement_gain':1.}
                base, bt=simulate(case,799001,treatment,hidden,trace=True,controller_config=config)
                reset, rt=simulate(case,799001,treatment,hidden,trace=True,controller_config=config,twin_class=AssimilatingTwin)
                assert base==reset and bt==rt
                old,ot=simulate(case,799001,treatment,hidden,trace=True,controller_config={**config,'order_alpha':.5},twin_class=SmoothedTwin)
                new,nt=simulate(case,799001,treatment,hidden,trace=True,controller_config={**config,'order_alpha':.5},twin_class=SmoothedAssimilatingTwin)
                assert old==new and ot==nt
                for gain in [.1,.5,1.]:
                    conf={**config,'measurement_gain':gain}
                    weekly=Treatment(architecture,'expiry_heuristic','weekly',.15)
                    daily=Treatment(architecture,'expiry_heuristic','daily',.15)
                    a,at=simulate(case,799001,weekly,hidden,trace=True,controller_config=conf,twin_class=AssimilatingTwin)
                    b,bt=simulate(case,799001,daily,hidden,trace=True,controller_config=conf,twin_class=WeeklyUseTwin)
                    for key in ['sync','state_refreshes_per_day']:
                        a.pop(key);b.pop(key)
                    assert a==b and at==bt
    case=OperatingCase(1,.2,5,.75,.02)
    hidden=environment(case,799002,84)
    altered=copy.deepcopy(hidden)
    altered.demand[40:]*=20;altered.delay[40:]=3
    altered.availability[40:]=0;altered.sensor_normals[41:]+=4
    for cls in [AssimilatingTwin,SmoothedAssimilatingTwin,WeeklyUseTwin]:
        tr=Treatment('Hybrid','expiry_heuristic','daily',.15)
        cfg={'coverage_days':4.,'measurement_gain':.5,'order_alpha':.3}
        _,a=simulate(case,799002,tr,hidden,trace=True,controller_config=cfg,twin_class=cls)
        _,b=simulate(case,799002,tr,altered,trace=True,controller_config=cfg,twin_class=cls)
        assert a[:40]==b[:40]
    p=Parameters(raw_life=5)
    snapshot=Factory(p).public_snapshot(-1)
    twin=AssimilatingTwin(p,'MRP','expiry_heuristic',snapshot,[(40.,25.)]*28,config={'measurement_gain':.25})
    packet=Snapshot(-1,((4,390.),),(((20,240.),),((20,150.),)),(),())
    twin.observe(packet)
    state=twin.estimate(0)
    assert np.isclose(state.raw.sum(),.75*195+.25*390)
    assert np.allclose(state.fg.sum(axis=2),[[.75*120+.25*240,.75*75+.25*150]])
    normals=np.array([2.,-3.,4.])
    raw=ScopedSensors(error_cv=.15,scope='raw_only').measure(snapshot,normals)
    finished=ScopedSensors(error_cv=.15,scope='finished_only').measure(snapshot,normals)
    assert raw.fg_lots==snapshot.fg_lots and raw.raw_lots!=snapshot.raw_lots
    assert finished.raw_lots==snapshot.raw_lots and finished.fg_lots!=snapshot.fg_lots
    assert ScopedSensors(error_cv=.15).measure(snapshot,normals)==Sensors(error_cv=.15).measure(snapshot,normals)
    root=Path(__file__).resolve().parent
    source=root.parent/'source/unpacked/Ice_Cream_Complete_Project/synchronization_sensitivity'
    for name in ['factory.py','twin.py']:
        assert hashlib.sha256((root/name).read_bytes()).digest()==hashlib.sha256((source/name).read_bytes()).digest()
    print('PASS: exact gain=1 baseline; original EWMA parity; daily-arrival/weekly-use equivalence; future noninterference; known-gain arithmetic; category-noise masks; unchanged original factory and twin.')

if __name__=='__main__':check()
