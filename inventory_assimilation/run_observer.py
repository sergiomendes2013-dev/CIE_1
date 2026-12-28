"""Locked training, validation, held-out evaluation, and threshold sensitivity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, csv, hashlib, json, time
import numpy as np
import pandas as pd
from experiment import OperatingCase, Treatment, environment, simulate
from assimilation import AssimilatingTwin, SmoothedAssimilatingTwin

ROOT = Path(__file__).resolve().parent
GAINS = (0.10, 0.25, 0.50, 0.75, 1.0)
SEEDS = {'training': (800000, 16), 'validation': (810000, 32),
         'test': (900000, 512), 'thresholds': (950000, 128),
         'robustness': (960000,128), 'ablation':(970000,128)}
ENDPOINTS = ['raw_loss_pct', 'service_level_pct', 'total_waste_liters',
             'production_order_change_liters_per_day', 'raw_order_change_liters_per_day',
             'raw_state_mae_liters', 'fg_state_mae_liters', 'state_normalized_mse']

def block(job):
    v, stage, start, count, selected = job
    case = OperatingCase(*[v[k] for k in ['case_id','demand_cv','raw_life',
                                         'nominal_utilization','failure_probability']])
    if stage == 'training':
        treatments = [(f'gain_{gain:g}', gain, 3, 2.) for gain in GAINS]
    else:
        gain = selected[str(v['inventory_error_cv'])]
        treatments = [('reset', 1., 3, 2.), ('fused', gain, 3, 2.)]
        if stage == 'thresholds':
            treatments = [(name, k, window, allowance)
                          for name, k, _, _ in treatments
                          for window, allowance in [(2,2.),(4,2.),(3,1.),(3,3.)]]
    # Each tuple: observer label, measurement gain, risk window, risk allowance,
    # coverage multiplier, order smoothing alpha, noise scope.
    treatments=[(*t,1.,1.,'all')for t in treatments]
    if stage=='robustness':
        treatments=[('reset',1.,3,2.,mult,alpha,'all')
                    for mult in [.75,1.,1.25] for alpha in [.3,.5,.7,1.]]
        treatments += [('fused',gain,3,2.,mult,1.,'all')for mult in [.75,1.,1.25]]
    if stage=='ablation':
        treatments=[(name,k,3,2.,1.,1.,scope)for name,k in [('reset',1.),('fused',gain)]
                    for scope in ['raw_only','finished_only']]
    rows = []
    for seed in range(start, start+count):
        hidden = environment(case, seed, 84)
        for observer, gain, window, allowance, multiplier, alpha, scope in treatments:
            for sync in ['daily', 'weekly']:
                treatment = Treatment(v['architecture'], 'expiry_heuristic', sync, v['inventory_error_cv'])
                result, _ = simulate(case, seed, treatment, hidden,
                                     controller_config={'coverage_days':v['weekly_coverage']*multiplier,
                                                        'measurement_gain':gain,
                                                        'risk_window_days':window,
                                                        'risk_allowance_days':allowance,'order_alpha':alpha},
                                     twin_class=SmoothedAssimilatingTwin if stage=='robustness' else AssimilatingTwin,
                                     sensor_scope=scope)
                rows.append({**result, 'stage':stage, 'observer':observer, 'measurement_gain':gain,
                             'coverage_days':v['weekly_coverage']*multiplier, 'risk_window_days':window,
                             'risk_allowance_days':allowance,'coverage_multiplier':multiplier,
                             'order_alpha':alpha,'sensor_scope':scope})
    return rows

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(stage):
    conditions = pd.read_csv(ROOT/'reference/conditions.csv').to_dict('records')
    selected = {}
    if stage != 'training':
        selected = json.loads((ROOT/'selected_gains.json').read_text())['gains']
    if stage in ['thresholds','robustness','ablation']:
        conditions = [v for v in conditions if v['raw_life']==5 and v['inventory_error_cv']==.15]
    start, n = SEEDS[stage]
    variants = {'training':len(GAINS),'thresholds':8,'robustness':15,'ablation':4}.get(stage,2)
    total = len(conditions)*n*variants*2
    jobs = [(v,stage,start+offset,min(16,n-offset),selected)
            for v in conditions for offset in range(0,n,16)]
    locked = {name:sha(ROOT/name) for name in ['factory.py','twin.py','experiment.py',
                                              'assimilation.py','measurement_ablation.py','run_observer.py','reference/conditions.csv']}
    if selected:
        locked['selected_gains.json'] = sha(ROOT/'selected_gains.json')
    (ROOT/f'{stage}_source_lock.json').write_text(json.dumps(locked,indent=2))
    done = 0; started = time.time(); writer = None
    with (ROOT/f'results/{stage}_runs.csv').open('w', newline='') as handle:
        with ProcessPoolExecutor(max_workers=8) as pool:
            for rows in pool.map(block, jobs, chunksize=1):
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader()
                writer.writerows(rows); done += len(rows)
                if done % 2048 == 0 or done == total:
                    handle.flush()
                    print(f'{stage}: {done}/{total} policy runs; {time.time()-started:.1f}s', flush=True)
    assert done == total
    assert all(sha(ROOT/k)==v for k,v in locked.items())
    status = {'stage':stage,'status':'completed','policy_runs':done,'replications_per_condition':n,
              'elapsed_seconds':time.time()-started,'source_lock_verified':True}
    (ROOT/f'{stage}_status.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status), flush=True)

def select():
    data = pd.read_csv(ROOT/'results/training_runs.csv')
    curve = data.groupby(['inventory_error_cv','measurement_gain']).state_normalized_mse.mean().reset_index()
    curve.to_csv(ROOT/'results/training_gain_curve.csv',index=False)
    selected = {}
    for error, values in curve.groupby('inventory_error_cv'):
        row = values.sort_values(['state_normalized_mse','measurement_gain'],ascending=[True,False]).iloc[0]
        selected[str(error)] = float(row.measurement_gain)
    receipt = {'gains':selected,'criterion':'mean normalized state squared error, pooled equally across conditions and frequencies',
               'scales_liters':[65,40,25],'training_seeds':[800000,800015],
               'selection_uses_loss_or_service':False,'shared_gain_for_daily_and_weekly':True,
               'training_sha256':sha(ROOT/'results/training_runs.csv')}
    (ROOT/'selected_gains.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=[*SEEDS,'select'])
    args=parser.parse_args()
    select() if args.stage=='select' else run(args.stage)
