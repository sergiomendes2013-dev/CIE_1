"""Paired, closed-loop factory/twin pilot. All policies decide once per day."""
from pathlib import Path
from dataclasses import dataclass,asdict
import argparse,csv,itertools,json,math,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from factory import Parameters,Factory,Sensors,DayShock
from twin import Twin
ROOT=Path(__file__).resolve().parent

@dataclass(frozen=True)
class OperatingCase:
    case_id:int
    demand_cv:float
    raw_life:int
    nominal_utilization:float
    failure_probability:float

@dataclass(frozen=True)
class Treatment:
    architecture:str
    rule:str
    sync:str
    inventory_error_cv:float
    def key(self):return f'{self.architecture}|{self.rule}|{self.sync}|{self.inventory_error_cv:.2f}'

@dataclass
class HiddenEnvironment:
    past:np.ndarray
    demand:np.ndarray
    delay:np.ndarray
    availability:np.ndarray
    sensor_normals:np.ndarray
    fingerprint:str

def environment(case,replication,days):
    """True future arrays stay in the runner and never enter a Twin constructor."""
    master=20261226
    seeds=[np.random.SeedSequence([master,replication,stream])for stream in [17,29,43,61]]
    dr,lr,fr,sr=[np.random.default_rng(s)for s in seeds]
    timeline=np.arange(-28,days)
    weekday=np.where(timeline%7>=5,1.12,.952)
    # Known only to the hidden factory generator; not used by the forecasting model.
    seasonal=1+.25*np.sin(2*np.pi*(timeline+14)/84)
    drop=np.where(timeline>=42,.65,1.)
    latent=np.array([40.,25.])[None,:]*weekday[:,None]*seasonal[:,None]*drop[:,None]
    sig=np.sqrt(np.log1p(case.demand_cv**2))
    # Continuous customer-order volumes, not Poisson counts; one raw liter per finished liter.
    all_demand=latent*np.exp(sig*dr.standard_normal((len(timeline),2))-.5*sig*sig)
    u=lr.random(days)
    delay=np.where(u<.8,0,np.where(u<.95,1,3))
    availability=(fr.random(days)>=case.failure_probability).astype(float)
    noise=sr.standard_normal((days+1,3))
    digest=hashlib.sha256(all_demand.tobytes()+delay.tobytes()+availability.tobytes()+noise.tobytes()).hexdigest()
    return HiddenEnvironment(all_demand[:28].copy(),all_demand[28:].copy(),delay,availability,noise,digest)

def simulate(case,replication,treatment,hidden,warmup=28,evaluation=56,trace=False,controller_config=None,twin_class=None,sensor_scope='all'):
    days=warmup+evaluation;p=Parameters(raw_life=case.raw_life,capacity=65/case.nominal_utilization)
    plant=Factory(p)
    interval=7 if treatment.sync=='weekly'else 1
    lag=2 if treatment.sync=='delayed'else 0
    sensors=Sensors(interval,lag,treatment.inventory_error_cv)
    if sensor_scope != 'all':
        from measurement_ablation import ScopedSensors
        sensors=ScopedSensors(interval,lag,treatment.inventory_error_cv,scope=sensor_scope)
    # Common startup audit is available to all; normal operating packet cadence starts afterward.
    first=sensors.measure(plant.public_snapshot(-1),hidden.sensor_normals[0])
    controller_type=Twin if twin_class is None else twin_class
    twin=controller_type(p,treatment.architecture,treatment.rule,first,hidden.past.tolist(),seed=777003+replication*1009,config=controller_config)
    total={k:0. for k in ['demand','served','raw_received','raw_waste','fg_waste','inventory','requested','launched','capacity','rejected_volume','wip']}
    ages=[];raw_errors=[];fg_errors=[];state_mse=[];revisions=0;refreshes=0;actions={};infeasible_start=0;raw_open=0.;records=[]
    production_changes=[];raw_changes=[];previous_production=None;previous_raw=None
    for day in range(days):
        if day==warmup:
            raw_open=plant.raw.quantity;infeasible_start=twin.infeasible_forecasts
        packets=sensors.deliver(day)
        for packet in packets:twin.observe(packet)
        if day>=warmup:refreshes+=len(packets)
        command,estimate,changed=twin.decide(day)
        if day>=warmup:
            production_changes.append(float(np.abs(np.asarray(command.production)-previous_production).sum()))
            raw_changes.append(abs(command.raw_order-previous_raw))
        previous_production=np.asarray(command.production);previous_raw=command.raw_order
        # Evaluator-only truth comparisons. These errors never enter the controller.
        if day>=warmup:
            ages.append(day-twin.observation.as_of)
            raw_errors.append(abs(float(estimate.raw.sum())-plant.raw.quantity))
            fg_errors.append(abs(float(estimate.fg.sum())-sum(x.quantity for x in plant.finished)))
            error=np.array([float(estimate.raw.sum())-plant.raw.quantity,
                            float(estimate.fg[0,0].sum())-plant.finished[0].quantity,
                            float(estimate.fg[0,1].sum())-plant.finished[1].quantity])
            state_mse.append(float(np.mean((error/np.array([65.,40.,25.]))**2)))
        shock=DayShock(tuple(hidden.demand[day]),int(hidden.delay[day]),float(hidden.availability[day]))
        outcome=plant.step(day,command,shock)
        # Customer order reports share one daily cadence in all cells, isolating inventory/process state freshness.
        twin.report_orders(tuple(shock.demand))
        sensors.publish(plant.public_snapshot(day),hidden.sensor_normals[day+1])
        if day>=warmup:
            for k in total:total[k]+=outcome[k]
            revisions+=changed;actions[command.label]=actions.get(command.label,0)+1
        if trace:records.append({'day':day,'warmup':day<warmup,'information_age':day-twin.observation.as_of,
            'snapshot_as_of':twin.observation.as_of,'action':command.label,'raw_order':command.raw_order,
            'product_0_order':command.production[0],'product_1_order':command.production[1],
            'plan_revised':changed,**outcome})
    assert twin.evaluations==days and abs(total['demand']-hidden.demand[warmup:].sum())<1e-6
    denominator=raw_open+total['raw_received']
    result={**asdict(case),'replication':replication+1,**asdict(treatment),'experiment_group':
        'main_2x2x2'if treatment.rule!='lookahead'and treatment.sync!='delayed'else
        ('lookahead_ablation'if treatment.rule=='lookahead'else'delay_sensitivity'),
        'raw_loss_pct':100*total['raw_waste']/denominator if denominator>0 else 0,
        'raw_waste_liters':total['raw_waste'],'fg_waste_liters':total['fg_waste'],
        'total_waste_liters':total['raw_waste']+total['fg_waste'],
        'service_level_pct':100*total['served']/total['demand'],
        'average_inventory_liters':total['inventory']/evaluation,'revisions_per_day':revisions/evaluation,
        'controller_evaluations_per_day':1.,'state_refreshes_per_day':refreshes/evaluation,
        'mean_information_age_days':float(np.mean(ages)),'raw_state_mae_liters':float(np.mean(raw_errors)),
        'fg_state_mae_liters':float(np.mean(fg_errors)),
        'state_normalized_mse':float(np.mean(state_mse)),
        'production_order_change_liters_per_day':float(np.mean(production_changes)),
        'raw_order_change_liters_per_day':float(np.mean(raw_changes)),
        'infeasible_forecast_days':twin.infeasible_forecasts-infeasible_start,
        'realized_utilization':total['launched']/total['capacity']if total['capacity']else 0,
        'service_floor_met':100*total['served']/total['demand']>=95,
        'demand_liters':total['demand'],'served_liters':total['served'],
        'raw_available_liters':denominator,'execution_shortfall_liters':total['rejected_volume'],
        'max_mass_error':plant.max_mass_error,'environment_sha256':hidden.fingerprint,
        'evaluation_days':evaluation,'warmup_days':warmup,
        **{f'action_{name}':actions.get(name,0)for name in ['maintain','advance','reduce','defer','heuristic']}}
    assert 0<=result['raw_loss_pct']<=100+1e-6 and 0<=result['service_level_pct']<=100+1e-6
    assert result['realized_utilization']<=1+1e-6
    return result,records

def ci(values):
    x=np.asarray(values,float);mean=x.mean()
    half=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))if len(x)>1 else float('nan')
    return float(mean),float(mean-half),float(mean+half)

def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return out

def analyze(df):
    group=['case_id','inventory_error_cv','architecture','rule','sync']
    summaries=[]
    metrics=['raw_loss_pct','service_level_pct','average_inventory_liters','revisions_per_day','total_waste_liters','mean_information_age_days','raw_state_mae_liters','fg_state_mae_liters']
    for keys,g in df.groupby(group):
        for metric in metrics:
            mean,lo,hi=ci(g[metric]);summaries.append([*keys,metric,len(g),mean,lo,hi,int(g.service_floor_met.sum())])
    pd.DataFrame(summaries,columns=[*group,'metric','n','mean','lower95','upper95','replications_meeting_service_floor']).to_csv(ROOT/'results/cell_summaries.csv',index=False)
    # Primary contrast fixed within architecture and expiry heuristic; operating and error cases retained.
    contrasts=[]
    selected=df[df.rule=='expiry_heuristic']
    for keys,g in selected.groupby(['case_id','inventory_error_cv','architecture']):
        for metric in metrics[:4]:
            wide=g.pivot(index='replication',columns='sync',values=metric)
            difference=wide['daily']-wide['weekly'];mean,lo,hi=ci(difference)
            p=1. if np.allclose(difference,0,atol=1e-12)else float(stats.ttest_1samp(difference,0).pvalue)
            contrasts.append([*keys,metric,len(difference),mean,lo,hi,p])
    primary=pd.DataFrame(contrasts,columns=['case_id','inventory_error_cv','architecture','metric','n','daily_minus_weekly','lower95','upper95','p'])
    # Only raw expiry loss is confirmatory primary response; other contrasts are exploratory.
    primary['p_holm_primary_raw_loss']=np.nan
    take=primary.metric=='raw_loss_pct'
    primary.loc[take,'p_holm_primary_raw_loss']=holm(primary.loc[take,'p'].to_numpy())
    primary.to_csv(ROOT/'results/primary_paired_contrasts.csv',index=False)
    # Grid averages preserve seed blocking across operating cases.
    grid=[]
    for keys,g in df.groupby(['inventory_error_cv','architecture','rule','sync']):
        for metric in metrics:
            values=g.groupby('replication')[metric].mean();mean,lo,hi=ci(values)
            grid.append([*keys,metric,len(values),mean,lo,hi])
    pd.DataFrame(grid,columns=['inventory_error_cv','architecture','rule','sync','metric','seed_blocks','mean','lower95','upper95']).to_csv(ROOT/'results/grid_summary.csv',index=False)
    assert (df.groupby(['case_id','replication']).demand_liters.nunique()==1).all()
    assert (df.groupby(['case_id','replication']).environment_sha256.nunique()==1).all()
    assert df.controller_evaluations_per_day.eq(1).all()
    assert not df.duplicated(['case_id','replication','architecture','rule','sync','inventory_error_cv']).any()
    assert df.max_mass_error.max()<1e-6

def run_block(job):
    case,rep,treatments=job
    hidden=environment(case,rep,84);rows=[];traces=[]
    for treatment in treatments:
        keep=case.case_id==1 and rep==0 and treatment.inventory_error_cv==0 and treatment.architecture=='Hybrid'and treatment.rule=='lookahead'
        result,records=simulate(case,rep,treatment,hidden,trace=keep)
        rows.append(result)
        if records:traces.append((treatment.sync,records))
    return case.case_id,rep,rows,traces

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--replications',type=int,default=10);parser.add_argument('--cases',type=int,default=16);parser.add_argument('--no-lookahead',action='store_true');parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args();(ROOT/'results').mkdir(exist_ok=True)
    cases=[OperatingCase(i+1,*v)for i,v in enumerate(itertools.product([.2,.5],[5,10],[.75,.95],[.02,.12]))][:args.cases]
    pd.DataFrame([asdict(c)for c in cases]).to_csv(ROOT/'operating_cases.csv',index=False)
    treatments=[Treatment(a,r,c,e)for a,r,c,e in itertools.product(['MRP','Hybrid'],['conventional','expiry_heuristic']+([]if args.no_lookahead else['lookahead']),['daily','weekly','delayed'],[0.,.15])]
    pd.DataFrame([asdict(t)for t in treatments]).to_csv(ROOT/'treatments.csv',index=False)
    started=time.time()
    if not args.analyze_only:
        rows=[]
        jobs=[(case,rep,treatments)for case in cases for rep in range(args.replications)]
        with ProcessPoolExecutor(max_workers=4)as executor:
            for case_id,rep,block,traces in executor.map(run_block,jobs,chunksize=1):
                rows.extend(block)
                for sync,records in traces:pd.DataFrame(records).to_csv(ROOT/f'results/trace_hybrid_lookahead_{sync}.csv',index=False)
                if rep==args.replications-1:
                    pd.DataFrame(rows).to_csv(ROOT/'results/pilot_runs.csv',index=False)
                    print(f'Completed operating case {case_id}/{len(cases)}; {len(rows)} paired policy runs',flush=True)
    df=pd.read_csv(ROOT/'results/pilot_runs.csv')
    assert len(df)==len(cases)*args.replications*len(treatments)
    analyze(df)
    manifest={'description':'Emulated digital twin pilot with separate factory and controller models; no real factory connection',
        'run_count':len(df),'replication_blocks':args.replications,'warmup_days':28,'evaluation_days':56,
        'main_cells':8,'operating_cases':len(cases),'inventory_error_CV':[0,.15],
        'decision_interval_days':1,'sync_modes':{'daily':{'interval':1,'delay':0},'weekly':{'interval':7,'delay':0},'delayed':{'interval':1,'delay':2}},
        'lookahead_is_supplemental':True,'lookahead_paths':8,'lookahead_horizon_days':28,
        'service_floor_pct':95,'service_constraint':'forecast screening only for supplemental lookahead; realized service is checked separately for every run',
        'elapsed_seconds':time.time()-started,'research_status':'synthetic pilot, not industrial validation or a confirmatory study'}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Validated all completed runs and saved paired contrasts.',flush=True)
if __name__=='__main__':main()
