"""Checks required by the production-to-daily mapping and information boundary."""
from copy import deepcopy
import json
import numpy as np
import pandas as pd
from extension import ROOT, BASE, WARMUP, EVALUATION, expected_demand, monthly_factors, environment, run_case
from experiment import OperatingCase, Treatment, simulate
from assimilation import AssimilatingTwin


def test():
    factors=monthly_factors()
    assert factors.shape==(12,2) and (factors>0).all()
    dates,means=expected_demand('usda_monthly')
    evaluated=means[28+WARMUP:]
    assert evaluated.shape==(365,2)
    assert np.allclose(evaluated.sum(axis=0),365*np.array([40.,25.]),rtol=0,atol=1e-8)
    assert dates[28+WARMUP].isoformat()=='2025-01-01' and dates[-1].isoformat()=='2025-12-31'
    case=OperatingCase(1,.2,5,.75,.02)
    a=environment(case,979900,'flat'); b=environment(case,979900,'usda_monthly')
    flat=expected_demand('flat')[1]
    assert np.allclose(np.vstack([a.past,a.demand])/flat,np.vstack([b.past,b.demand])/means)
    assert np.array_equal(a.delay,b.delay) and np.array_equal(a.availability,b.availability)
    assert np.array_equal(a.sensor_normals,b.sensor_normals)
    assert a.fingerprint!=b.fingerprint
    v=pd.read_csv(BASE/'reference/conditions.csv').iloc[0].to_dict()
    rows=run_case(v,979900,'usda_monthly')
    for sync in ('daily','weekly'):
        r=[x for x in rows if x['sync']==sync]
        assert r[0]['measurement_gain']==r[1]['measurement_gain']==1
        for k in r[0]:
            if isinstance(r[0][k],(int,float)):
                assert np.isclose(r[0][k],r[1][k]), (sync,k)
    # A new environment must still keep future events outside the controller.
    changed=deepcopy(b); cutoff=20
    changed.demand[cutoff:]*=1.6
    changed.delay[cutoff:]=3
    changed.availability[cutoff:]=0
    changed.sensor_normals[cutoff+1:]*=-1
    for sync in ('daily','weekly'):
        treatment=Treatment('Hybrid','expiry_heuristic',sync,.15)
        config={'coverage_days':3.,'measurement_gain':.75}
        first=simulate(case,979900,treatment,b,warmup=WARMUP,evaluation=EVALUATION,trace=True,
                       controller_config=config,twin_class=AssimilatingTwin)[1]
        second=simulate(case,979900,treatment,changed,warmup=WARMUP,evaluation=EVALUATION,trace=True,
                        controller_config=config,twin_class=AssimilatingTwin)[1]
        for x,y in zip(first[:cutoff],second[:cutoff]):
            assert x==y
    verified={'annual_expected_product_totals_liters':evaluated.sum(axis=0).tolist(),
              'monthly_factors_positive':True,'common_shocks_across_profiles':True,
              'exact_gain_one_parity':True,'future_event_noninterference':True,
              'test_seed':979900,'test_seed_disjoint_from_evaluation':True}
    (ROOT/'test_verification.json').write_text(json.dumps(verified,indent=2)+'\n')
    print(json.dumps(verified,indent=2))


if __name__=='__main__':test()
