"""Paired contrasts, endpoint-specific simultaneous intervals, and complete accounting."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from scipy import stats
from run_observer import ENDPOINTS

ROOT=Path(__file__).resolve().parent
KEYS=['case_id','architecture','inventory_error_cv']
CONTRASTS={
    'reset_frequency':{'reset_daily':1,'reset_weekly':-1},
    'fused_frequency':{'fused_daily':1,'fused_weekly':-1},
    'daily_assimilation':{'fused_daily':1,'reset_daily':-1},
    'weekly_assimilation':{'fused_weekly':1,'reset_weekly':-1},
    'frequency_by_assimilation':{'fused_daily':1,'fused_weekly':-1,'reset_daily':-1,'reset_weekly':1}}

def interval(x,m):
    x=np.asarray(x,float)
    assert len(x)>1 and np.isfinite(x).all()
    mean=float(x.mean());half=float(stats.t.ppf(1-.05/(2*m),len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return mean,mean-half,mean+half

def classify(lo,hi):
    if hi<-.5:return 'relevant_reduction'
    if lo>.5:return 'relevant_increase'
    if lo>=-.5 and hi<=.5:return 'within_margin'
    return 'unresolved'

def mean_lower(x):
    return float(x.mean()-stats.t.ppf(.95,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))

def contrasts(data,m,extras=None):
    rows=[]
    keys=KEYS+(extras or [])
    data=data.copy();data['variant']=data.observer+'_'+data.sync
    for labels,g in data.groupby(keys,dropna=False):
        if not isinstance(labels,tuple):labels=(labels,)
        info=dict(zip(keys,labels))
        info.update({k:g.iloc[0][k]for k in ['demand_cv','raw_life','nominal_utilization','failure_probability','coverage_days']})
        assert not g.duplicated(['replication','variant']).any()
        service=g.pivot(index='replication',columns='variant',values='service_level_pct')
        for name,weights in CONTRASTS.items():
            row={**info,'contrast':name,'n':len(service),'family_size':m}
            for endpoint in ENDPOINTS:
                wide=g.pivot(index='replication',columns='variant',values=endpoint)
                assert wide.notna().all().all()
                x=sum(wide[v]*weight for v,weight in weights.items())
                for suffix,value in zip(['difference','lower95','upper95'],interval(x,m)):
                    row[endpoint+'_'+suffix]=value
            row['raw_loss_classification']=classify(row['raw_loss_pct_lower95'],row['raw_loss_pct_upper95'])
            if name in ['reset_frequency','fused_frequency']:
                observer=name.split('_')[0]
                a=service[observer+'_daily'];b=service[observer+'_weekly']
                row.update(daily_service_mean=a.mean(),weekly_service_mean=b.mean(),
                           daily_service_lower95=mean_lower(a),weekly_service_lower95=mean_lower(b))
                row['service_comparable']=(row['daily_service_lower95']>=95 and row['weekly_service_lower95']>=95
                                           and row['service_level_pct_lower95']>=-.5 and row['service_level_pct_upper95']<=.5)
            rows.append(row)
    return pd.DataFrame(rows)

def verify(data,stage):
    assert np.isfinite(data.select_dtypes(include='number')).all().all()
    assert data.max_mass_error.max()<1e-6
    assert (data.groupby(['case_id','replication']).environment_sha256.nunique()==1).all()
    assert (data.groupby(['case_id','replication']).demand_liters.nunique()==1).all()
    assert data.controller_evaluations_per_day.eq(1).all()
    # Shared coverage and gain within each daily-weekly pair.
    group=KEYS+['observer','risk_window_days','risk_allowance_days','coverage_multiplier','order_alpha','sensor_scope']
    assert (data.groupby(group).coverage_days.nunique()==1).all()
    assert (data.groupby(group).measurement_gain.nunique()==1).all()
    if stage in ['test','validation']:
        assert len(data)==64*(512 if stage=='test' else 32)*4
    return {'rows':len(data),'maximum_material_balance_error':float(data.max_mass_error.max()),
            'common_environments':True,'same_coverage_within_frequency_pairs':True}

def economics(data,main):
    rows=[]
    for labels,g in data.groupby(KEYS+['observer']):
        info=dict(zip(KEYS+['observer'],labels))
        wide={k:g.pivot(index='replication',columns='sync',values=k)for k in
              ['raw_waste_liters','fg_waste_liters','demand_liters','served_liters','average_inventory_liters','state_refreshes_per_day']}
        diff=lambda k:wide[k]['daily']-wide[k]['weekly']
        updates=56*diff('state_refreshes_per_day')
        assert np.allclose(updates,48.)
        row={**info,'extra_updates':48.,'delta_raw_expiry_liters':diff('raw_waste_liters').mean(),
             'delta_finished_expiry_liters':diff('fg_waste_liters').mean(),
             'delta_unmet_demand_liters':(diff('demand_liters')-diff('served_liters')).mean(),
             'delta_inventory_liter_days':56*diff('average_inventory_liters').mean()}
        cost=diff('raw_waste_liters')+diff('fg_waste_liters')
        mean,lo,hi=interval(cost,128)
        row.update(equal_expiry_value_delta_liters=mean,
                   waste_only_break_even_update_cost_liter_equivalents=-mean/48,
                   break_even_lower95=-hi/48,break_even_upper95=-lo/48)
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/'results/economic_coefficients.csv',index=False)

def robustness(data):
    # 384 observer/frequency contrasts plus 288 smoothing effects and 144
    # frequency-by-smoothing interactions; family 1008 is conservative for 816.
    rows=[]
    reset=data[data.observer=='reset']
    for labels,g in reset.groupby(KEYS+['coverage_multiplier','order_alpha']):
        info=dict(zip(KEYS+['coverage_multiplier','order_alpha'],labels))
        row={**info,'contrast':'reset_frequency','n':128,'family_size':1008}
        for endpoint in ENDPOINTS:
            w=g.pivot(index='replication',columns='sync',values=endpoint)
            for suffix,val in zip(['difference','lower95','upper95'],interval(w.daily-w.weekly,1008)):
                row[endpoint+'_'+suffix]=val
        sv=g.pivot(index='replication',columns='sync',values='service_level_pct')
        row['service_comparable']=(mean_lower(sv.daily)>=95 and mean_lower(sv.weekly)>=95
                                   and row['service_level_pct_lower95']>=-.5 and row['service_level_pct_upper95']<=.5)
        rows.append(row)
    subset=data[data.order_alpha==1.]
    other=contrasts(subset,1008,['coverage_multiplier'])
    other=other[other.contrast!='reset_frequency']
    rows.extend(other.to_dict('records'))
    for labels,g in reset.groupby(KEYS+['coverage_multiplier']):
        info=dict(zip(KEYS+['coverage_multiplier'],labels))
        for alpha in [.3,.5,.7]:
            for contrast in ['daily_smoothing','weekly_smoothing','frequency_by_smoothing']:
                row={**info,'order_alpha':alpha,'contrast':contrast,'n':128,'family_size':1008}
                for endpoint in ENDPOINTS:
                    w=g.pivot(index='replication',columns=['sync','order_alpha'],values=endpoint)
                    dd=w[('daily',alpha)]-w[('daily',1.)]
                    dw=w[('weekly',alpha)]-w[('weekly',1.)]
                    diff=dd if contrast=='daily_smoothing' else dw if contrast=='weekly_smoothing' else dd-dw
                    for suffix,val in zip(['difference','lower95','upper95'],interval(diff,1008)):
                        row[endpoint+'_'+suffix]=val
                rows.append(row)
    result=pd.DataFrame(rows)
    assert len(result)==816
    result['raw_loss_classification']=[classify(l,h)for l,h in zip(result.raw_loss_pct_lower95,result.raw_loss_pct_upper95)]
    return result

def analyze(stage):
    data=pd.read_csv(ROOT/f'results/{stage}_runs.csv')
    verified=verify(data,stage)
    if stage in ['test','validation']:
        result=contrasts(data,320)
    elif stage=='thresholds':result=contrasts(data,320,['risk_window_days','risk_allowance_days'])
    elif stage=='ablation':result=contrasts(data,160,['sensor_scope'])
    else:result=robustness(data)
    result.to_csv(ROOT/f'results/{stage}_contrasts.csv',index=False)
    summary={}
    for label,g in result.groupby('contrast'):
        summary[label]={'conditions':len(g),'loss_classifications':g.raw_loss_classification.value_counts().to_dict(),
                        'state_mse_reduced':int((g.state_normalized_mse_upper95<0).sum()),
                        'loss_intervals_below_zero':int((g.raw_loss_pct_upper95<0).sum()),
                        'loss_intervals_above_zero':int((g.raw_loss_pct_lower95>0).sum())}
        if 'service_comparable'in g:
            summary[label]['service_comparable']=int(g.service_comparable.fillna(False).sum())
    (ROOT/f'results/{stage}_summary.json').write_text(json.dumps({'verification':verified,'contrasts':summary},indent=2))
    if stage=='test':
        economics(data,result)
        means=data.groupby(KEYS+['observer','sync'])[ENDPOINTS+['raw_waste_liters','fg_waste_liters']].mean().reset_index()
        means.to_csv(ROOT/'results/test_policy_means.csv',index=False)
    print(json.dumps({'stage':stage,'verification':verified,'contrasts':summary},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['validation','test','thresholds','robustness','ablation'])
    analyze(p.parse_args().stage)
