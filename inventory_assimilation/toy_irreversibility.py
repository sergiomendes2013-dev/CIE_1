"""Exact short-window commitment model, developed after the held-out main study.
No claim that its static observation window reproduces the factory's dynamics.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm
ROOT=Path(__file__).resolve().parent

def expected_expiry(R,T,D,cv,n):
    if cv==0:return max(0.,R+max(T-R,0.)-D)
    sigma=np.sqrt(np.log1p(cv*cv))
    lower=max(D-R,0.)
    base=max(R-D,0.)
    if lower>=T:return base
    def survival(q):
        boundary=(T-q)/R
        if boundary<=0:return 0.
        F=norm.cdf((np.log(boundary)+.5*sigma*sigma)/sigma)
        return -np.expm1(n*np.log1p(-min(F,1.-1e-16)))
    return base+quad(survival,lower,T,epsabs=1e-11,epsrel=1e-10)[0]

def run():
    rng=np.random.default_rng(2026122605)
    N=200000;R=1.1;T=1.;D=R
    rows=[];largest_z=0.
    for cv in [0.,.05,.1,.15,.25,.5]:
        sigma=np.sqrt(np.log1p(cv*cv))
        y=R*np.exp(sigma*rng.standard_normal((N,7))-.5*sigma*sigma)
        for gain in [1.,.75]:
            x=np.full(N,R);pending=np.zeros(N);maxgap=np.zeros(N)
            last_waste=np.zeros(N)
            for j in range(7):
                x=(1-gain)*x+gain*y[:,j]
                gap=np.maximum(T-x,0.)
                order=np.maximum(T-x-pending,0.)
                pending+=order;maxgap=np.maximum(maxgap,gap)
                assert np.allclose(pending,maxgap,rtol=0,atol=1e-14)
                waste=np.maximum(R+pending-D,0.)
                reversible=np.maximum(R+gap-D,0.)
                assert np.all(waste+1e-14>=reversible)
                assert np.all(waste+1e-14>=last_waste)
                last_waste=waste
                if j+1 not in [1,2,4,7]:continue
                exact=expected_expiry(R,T,D,cv,j+1)if gain==1. else np.nan
                se=float(waste.std(ddof=1)/np.sqrt(N))
                if gain==1. and se>0:
                    z=abs(waste.mean()-exact)/se;largest_z=max(largest_z,z);assert z<5
                rows.append({'raw_stock':R,'target':T,'terminal_demand':D,'measurement_cv':cv,
                             'measurement_gain':gain,'observations_in_commitment_window':j+1,
                             'irreversible_expiry_mc_mean':float(waste.mean()),'irreversible_expiry_mc_se':se,
                             'irreversible_expiry_exact':exact,
                             'reversible_expiry_mc_mean':float(reversible.mean()),
                             'reversible_expiry_exact':expected_expiry(R,T,D,cv,1)if gain==1 else np.nan,
                             'replications':N})
    # Test the general demand expression, including no-waste and initial surplus regimes.
    for demand in [.8,1.1,1.5,2.2]:
        cv=.15;n=4;sigma=np.sqrt(np.log1p(cv*cv))
        y=R*np.exp(sigma*rng.standard_normal((N,n))-.5*sigma*sigma)
        q=np.maximum(T-y.min(axis=1),0.);w=np.maximum(R+q-demand,0.)
        exact=expected_expiry(R,T,demand,cv,n)
        se=w.std(ddof=1)/np.sqrt(N)
        assert abs(w.mean()-exact)<max(5*se,1e-10)
    out=pd.DataFrame(rows);out.to_csv(ROOT/'results/toy_irreversibility.csv',index=False)
    checks={'status':'passed','timing':'analytical follow-up after main held-out findings',
      'paired_paths_per_setting':N,'exact_maximum_identity':True,'prefix_monotonicity_for_both_gains':True,
      'irreversible_at_least_reversible_on_same_path':True,
      'general_demand_integral_checks':4,'maximum_standardized_mc_quadrature_discrepancy':largest_z,
      'interpretation':'A sufficient mechanism in a no-flow commitment window; not identification of the factory mechanism.'}
    (ROOT/'toy_verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))

if __name__=='__main__':run()
