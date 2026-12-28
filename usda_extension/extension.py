"""Production-proxy seasonality; original factory and observer remain unchanged."""
from pathlib import Path
from datetime import date, timedelta
import calendar
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'inventory_assimilation'
sys.path.insert(0, str(BASE))
from experiment import HiddenEnvironment, OperatingCase, Treatment, simulate
from assimilation import AssimilatingTwin

PRODUCTS = ('Ice cream, regular hard', 'Ice cream, lowfat total')
WARMUP, EVALUATION = 28, 365
START = date(2025, 1, 1) - timedelta(days=WARMUP)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def monthly_factors():
    data = pd.read_csv(ROOT / 'data/USDA_Ice_Cream_Monthly_Production.csv')
    data['year'] = data.month.str[:4].astype(int)
    data['month_number'] = data.month.str[5:7].astype(int)
    data = data[data.year == 2025]
    assert len(data) == 24
    factors = np.zeros((12, 2))
    for i, product in enumerate(PRODUCTS):
        values = data[data['product'] == product].sort_values('month_number')
        assert values.month_number.tolist() == list(range(1, 13))
        volumes = values.production_1000_gallons.to_numpy(float)
        days = np.array([calendar.monthrange(2025, m)[1] for m in range(1, 13)])
        factors[:, i] = (volumes / days) / (volumes.sum() / 365)
        assert np.isclose((factors[:, i] * days).sum() / 365, 1)
    return factors


def expected_demand(profile):
    if profile not in ('flat', 'usda_monthly'):
        raise ValueError(profile)
    dates = [START + timedelta(days=int(d)) for d in range(-28, WARMUP + EVALUATION)]
    factors = monthly_factors()
    shape = np.ones((len(dates), 2)) if profile == 'flat' else factors[[d.month-1 for d in dates]]
    return dates, shape * np.array([40., 25.])


def environment(case, seed, profile):
    days = WARMUP + EVALUATION
    generators = [np.random.default_rng(np.random.SeedSequence([20261227, seed, s]))
                  for s in (17, 29, 43, 61)]
    dr, lr, fr, sr = generators
    _, latent = expected_demand(profile)
    sig = np.sqrt(np.log1p(case.demand_cv ** 2))
    demand = latent * np.exp(sig * dr.standard_normal(latent.shape) - .5 * sig * sig)
    u = lr.random(days)
    delay = np.where(u < .8, 0, np.where(u < .95, 1, 3))
    availability = (fr.random(days) >= case.failure_probability).astype(float)
    noise = sr.standard_normal((days + 1, 3))
    digest = hashlib.sha256(demand.tobytes() + delay.tobytes() + availability.tobytes() + noise.tobytes()).hexdigest()
    return HiddenEnvironment(demand[:28].copy(), demand[28:].copy(), delay, availability, noise, digest)


def run_case(v, seed, profile):
    case = OperatingCase(*[v[k] for k in ('case_id', 'demand_cv', 'raw_life',
                                        'nominal_utilization', 'failure_probability')])
    hidden = environment(case, seed, profile)
    gains = json.loads((BASE / 'selected_gains.json').read_text())['gains']
    rows = []
    for observer, gain in [('reset', 1.), ('fused', gains[str(v['inventory_error_cv'])])]:
        for sync in ('daily', 'weekly'):
            treatment = Treatment(v['architecture'], 'expiry_heuristic', sync, v['inventory_error_cv'])
            result, _ = simulate(case, seed, treatment, hidden, warmup=WARMUP, evaluation=EVALUATION,
                                 controller_config={'coverage_days':v['weekly_coverage'], 'measurement_gain':gain},
                                 twin_class=AssimilatingTwin)
            rows.append({**result, 'profile':profile, 'observer':observer, 'measurement_gain':gain,
                         'coverage_days':v['weekly_coverage'], 'risk_window_days':3,
                         'risk_allowance_days':2., 'coverage_multiplier':1., 'order_alpha':1.,
                         'sensor_scope':'all', 'stage':'usda_extension'})
    return rows
