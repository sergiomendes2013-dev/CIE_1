"""Run once from frozen source, using disjoint seeds; no outcome-driven tuning."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import time
import pandas as pd
from extension import ROOT, BASE, sha, run_case


def block(job):
    v, start, count = job
    rows = []
    for seed in range(start, start + count):
        for profile in ('flat', 'usda_monthly'):
            rows.extend(run_case(v, seed, profile))
    return rows


def inputs():
    files = [*ROOT.glob('*.py'), ROOT/'protocol.json', * (ROOT/'data').glob('*')]
    files += [BASE/n for n in ('factory.py', 'twin.py', 'experiment.py', 'assimilation.py',
                               'measurement_ablation.py', 'run_observer.py', 'analyze_observer.py',
                               'selected_gains.json', 'reference/conditions.csv')]
    return {str(p.relative_to(ROOT.parent)):sha(p) for p in sorted(files) if p.is_file()}


def run(workers):
    protocol = json.loads((ROOT/'protocol.json').read_text())
    count = protocol['replications_per_condition']; start = protocol['seed_start']
    conditions = pd.read_csv(BASE/'reference/conditions.csv').to_dict('records')
    lock = json.loads((ROOT/'source_lock.json').read_text())
    assert lock == inputs(), 'Extension source changed since pre-evaluation lock'
    output = ROOT/'results'; output.mkdir(exist_ok=True)
    result = output/'runs.csv'
    if result.exists(): raise FileExistsError('Use a fresh copy to rerun; existing runs are protected')
    jobs = [(v, start+offset, min(8, count-offset)) for v in conditions for offset in range(0, count, 8)]
    started = time.time(); done=0; writer=None
    with result.open('w', newline='') as handle:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rows in pool.map(block, jobs, chunksize=1):
                if writer is None:
                    writer=csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader()
                writer.writerows(rows); done += len(rows)
                if done % 1024 == 0:
                    handle.flush()
                    print(f'{done}/{protocol["policy_runs"]} policy runs; {time.time()-started:.1f}s', flush=True)
    assert done == protocol['policy_runs']
    assert lock == inputs(), 'Extension source changed during evaluation'
    status={'status':'completed', 'policy_runs':done, 'replications':count,
            'elapsed_seconds':time.time()-started, 'source_lock_verified':True,
            'runs_sha256':sha(result)}
    (ROOT/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8)
    run(p.parse_args().workers)
