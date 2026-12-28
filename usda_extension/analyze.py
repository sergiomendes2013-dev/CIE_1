"""Complete paired inference, retaining every prespecified condition."""
import json
import numpy as np
import pandas as pd
from extension import ROOT, BASE, sha
from analyze_observer import CONTRASTS, ENDPOINTS, KEYS, classify, contrasts, interval


def analyze():
    data=pd.read_csv(ROOT/'results/runs.csv')
    protocol=json.loads((ROOT/'protocol.json').read_text())
    assert len(data)==protocol['policy_runs']
    n=protocol['replications_per_condition']; m=768
    assert np.isfinite(data.select_dtypes(include='number')).all().all()
    assert data.max_mass_error.max()<1e-6
    assert set(data.replication)==set(range(980001,980129))
    assert not data.duplicated(KEYS+['replication','profile','observer','sync']).any()
    assert (data.groupby(['case_id','replication','profile']).environment_sha256.nunique()==1).all()
    assert (data.groupby(['case_id','replication','profile']).demand_liters.nunique()==1).all()
    assert (data.groupby(KEYS).coverage_days.nunique()==1).all()
    assert (data.groupby(KEYS+['observer']).measurement_gain.nunique()==1).all()
    assert data.evaluation_days.eq(365).all() and data.warmup_days.eq(28).all()
    within=contrasts(data,m,['profile'])
    assert len(within)==640 and within.n.eq(n).all()
    within.to_csv(ROOT/'results/within_profile_contrasts.csv',index=False)
    between=[]
    for labels,g in data.groupby(KEYS+['observer']):
        row=dict(zip(KEYS+['observer'],labels))
        row.update(contrast='profile_by_frequency', n=n, family_size=m)
        for endpoint in ENDPOINTS:
            w=g.pivot(index='replication',columns=['profile','sync'],values=endpoint)
            delta=(w[('usda_monthly','daily')]-w[('usda_monthly','weekly')]
                   -w[('flat','daily')]+w[('flat','weekly')])
            for suffix,value in zip(['difference','lower95','upper95'],interval(delta,m)):
                row[endpoint+'_'+suffix]=value
        row['raw_loss_classification']=classify(row['raw_loss_pct_lower95'],row['raw_loss_pct_upper95'])
        between.append(row)
    between=pd.DataFrame(between); assert len(between)==128
    between.to_csv(ROOT/'results/profile_interactions.csv',index=False)
    numeric=ENDPOINTS+['raw_waste_liters','fg_waste_liters','demand_liters','served_liters','state_refreshes_per_day']
    means=data.groupby(KEYS+['profile','observer','sync'])[numeric].mean().reset_index()
    means.to_csv(ROOT/'results/policy_means.csv',index=False)
    summary={}
    for profile,g in within.groupby('profile'):
        summary[profile]={}
        for name,group in g.groupby('contrast'):
            value={'conditions':len(group),'raw_loss':group.raw_loss_classification.value_counts().to_dict(),
                   'state_mse_lower':int(group.state_normalized_mse_upper95.lt(0).sum())}
            if name in ('reset_frequency','fused_frequency'):
                good=group.service_comparable.fillna(False).astype(bool)
                value.update(service_comparable=int(good.sum()),
                             relevant_increase_and_service=int((good & group.raw_loss_classification.eq('relevant_increase')).sum()),
                             relevant_reduction_and_service=int((good & group.raw_loss_classification.eq('relevant_reduction')).sum()))
            summary[profile][name]=value
    noisy=within[(within.inventory_error_cv==.15)&(within.contrast=='daily_assimilation')]
    noisy_summary={p:{'conditions':len(g),'mse_lower':int(g.state_normalized_mse_upper95.lt(0).sum())}
                   for p,g in noisy.groupby('profile')}
    interactions={o:g.raw_loss_classification.value_counts().to_dict() for o,g in between.groupby('observer')}
    result={'policy_runs':len(data),'replications_per_condition':n,'within_profile_contrasts':len(within),
            'between_profile_contrasts':len(between),'endpoint_family_size':m,
            'profiles':summary,'noisy_daily_assimilation':noisy_summary,
            'profile_by_frequency_loss_classification':interactions,
            'maximum_mass_error':float(data.max_mass_error.max()),
            'inference_unit':'Simulated paired shock path conditional on one fixed production profile',
            'observed_plant_demand_used':False,'runs_sha256':sha(ROOT/'results/runs.csv')}
    (ROOT/'results/summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':analyze()
