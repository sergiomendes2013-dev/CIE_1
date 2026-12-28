"""Independent age-cohort estimator and prediction model; no access to Factory."""
from dataclasses import dataclass
import math
import numpy as np
from factory import Command,Snapshot,Parameters

@dataclass
class Belief:
    raw: np.ndarray
    fg: np.ndarray
    raw_pipeline: np.ndarray
    fg_wip: np.ndarray
    day: int
    def copy(self):return Belief(self.raw.copy(),self.fg.copy(),self.raw_pipeline.copy(),self.fg_wip.copy(),self.day)

def consume(cohorts,requests):
    """Vector FEFO over batch and product axes; final axis is remaining life."""
    before=np.cumsum(cohorts,axis=-1)-cohorts
    taken=np.minimum(cohorts,np.maximum(0.,np.asarray(requests)[...,None]-before))
    cohorts-=taken
    return taken.sum(axis=-1)

def model_step(b,raw_orders,production,demand,p,availability=1.):
    """One model day, independently implemented using dense age cohorts."""
    b.raw[:,-1]+=b.raw_pipeline[:,0]
    b.fg[:,:,-1]+=b.fg_wip
    production=np.maximum(0.,production)
    requested=production.sum(axis=1)
    feasible=np.minimum(requested,np.minimum(b.raw.sum(axis=1),p.capacity*np.asarray(availability)))
    scale=np.divide(feasible,requested,out=np.zeros_like(feasible),where=requested>0)
    launched=production*scale[:,None]
    consume(b.raw,launched.sum(axis=1))
    fulfilled=consume(b.fg,demand)
    raw_waste=b.raw[:,0].copy();fg_waste=b.fg[:,:,0].sum(axis=1)
    b.raw[:,:-1]=b.raw[:,1:];b.raw[:,-1]=0
    b.fg[:,:,:-1]=b.fg[:,:,1:];b.fg[:,:,-1]=0
    b.raw_pipeline[:,:-1]=b.raw_pipeline[:,1:];b.raw_pipeline[:,-1]=0
    b.raw_pipeline[:,p.supplier_lead-1]+=raw_orders
    b.fg_wip=launched
    b.day+=1
    return raw_waste,fg_waste,fulfilled.sum(axis=1),b.raw.sum(axis=1)+b.fg.sum(axis=(1,2))

class Twin:
    """Only observes a Snapshot and past customer-order reports supplied by the runner."""
    def __init__(self,p,architecture,rule,initial_snapshot,history,seed=991827,config=None):
        assert isinstance(initial_snapshot,Snapshot)
        self.parameters=p;self.architecture=architecture;self.rule=rule;self.observation=initial_snapshot
        self.history=[tuple(x)for x in history];self.initial_history_days=len(history);self.commands={};self.seed=seed
        self.previous_plan={};self.revisions=0;self.evaluations=0;self.infeasible_forecasts=0;self.refreshes=0
        self.actions={x:0 for x in ['maintain','advance','reduce','defer','heuristic']}
        self.config=dict(config or {})
        self.coverage_days=float(self.config.get('coverage_days',4.))
        self.minimum_service=float(self.config.get('mc_target',.95));self.horizon=28;self.rollout_paths=8
    def observe(self,packet):
        assert packet.as_of>=self.observation.as_of
        self.observation=packet;self.refreshes+=1
    def report_orders(self,past_demand):self.history.append(tuple(past_demand))
    def forecast(self):
        h=np.asarray(self.history[-28:],float)
        mean=np.maximum(.1,h.mean(axis=0))
        cv=np.maximum(.1,h.std(axis=0,ddof=1)/mean)
        recent=np.maximum(.1,np.asarray(self.history[-7:]).mean(axis=0))
        return mean,cv,recent
    def estimate(self,day):
        p=self.parameters;s=self.observation;start=s.as_of+1
        raw=np.zeros((1,p.raw_life));fg=np.zeros((1,2,p.fg_life));pipeline=np.zeros((1,p.supplier_lead+5));wip=np.zeros((1,2))
        for expiry,q in s.raw_lots:
            k=expiry-start
            if 0<=k<p.raw_life:raw[0,k]+=q
        for i,lots in enumerate(s.fg_lots):
            for expiry,q in lots:
                k=expiry-start
                if 0<=k<p.fg_life:fg[0,i,k]+=q
        for promised,q in s.raw_orders:
            residual=max(1,promised-start)if promised<=s.as_of else promised-start
            pipeline[0,min(pipeline.shape[1]-1,max(0,residual))]+=q
        for due,i,q in s.wip:
            if due<=start:wip[0,i]+=q
        b=Belief(raw,fg,pipeline,wip,start)
        mean,_,_=self.forecast()
        while b.day<day:
            action=self.commands[b.day]
            observed_demand=np.asarray(self.history[self.initial_history_days+b.day],float)[None,:]
            model_step(b,np.array([action.raw_order]),np.asarray(action.production)[None,:],observed_demand,p,availability=.95)
        assert b.day==day
        return b
    def base_order(self,b):
        p=self.parameters;mean,_,recent=self.forecast()
        raw_target=(p.supplier_lead+3)*mean.sum()
        raw_ip=b.raw.sum()+b.raw_pipeline.sum()
        raw_order=50*math.ceil(max(0.,raw_target-raw_ip)/50)
        finished_ip=b.fg.sum(axis=2)[0]+b.fg_wip[0]
        daily=mean if self.architecture=='MRP'else recent
        target=self.coverage_days*daily
        gap=np.maximum(0,target-finished_ip)
        if self.architecture=='Hybrid':gap=np.where(finished_ip<=target-daily,gap,0.)
        return raw_order,gap
    def simple_heuristic(self,b,raw_order,q):
        mean,_,_=self.forecast();p=self.parameters
        raw_at_risk=b.raw[0,:min(3,p.raw_life)].sum()
        # Conservative mean depletion proxy, not an optimizer or a claim of service feasibility.
        extra=max(0.,raw_at_risk-2*mean.sum())
        q=q+extra*mean/mean.sum()
        maximum=np.maximum(0.,max(7.,self.coverage_days+3)*mean-(b.fg.sum(axis=2)[0]+b.fg_wip[0]))
        q=np.minimum(q,maximum)
        if b.raw.sum()>mean.sum()*p.raw_life:raw_order=0.
        return Command(raw_order,tuple(q),'heuristic')
    def lookahead(self,b,raw_order,q,day):
        """Supplemental four-candidate Monte Carlo heuristic, separate from main 2^3."""
        p=self.parameters;mean,cv,recent=self.forecast()
        risk=max(0.,b.raw[0,:min(3,p.raw_life)].sum()-2*mean.sum())
        advance=1.4*q+risk*mean/mean.sum()
        maximum=np.maximum(0.,max(7.,self.coverage_days+3)*mean-b.fg.sum(axis=2)[0]-b.fg_wip[0])
        qs=np.stack([q,np.minimum(advance,maximum),.5*q,np.zeros(2)])
        rs=np.array([raw_order,raw_order,50*math.floor(.5*raw_order/50),0.])
        names=['maintain','advance','reduce','defer'];K=4;P=self.rollout_paths;H=self.horizon
        # Independent controller RNG; common candidate futures, no plant event sequence.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,day,841]))
        sig=np.sqrt(np.log1p(cv*cv))
        futures=mean[None,None,:]*np.exp(sig[None,None,:]*rng.standard_normal((P,H,2))-.5*sig[None,None,:]**2)
        availability=(rng.random((P,H))>.05).astype(float)
        rollout=Belief(np.repeat(b.raw,K*P,axis=0),np.repeat(b.fg,K*P,axis=0),np.repeat(b.raw_pipeline,K*P,axis=0),np.repeat(b.fg_wip,K*P,axis=0),b.day)
        raw_waste=np.zeros(K*P);fg_waste=np.zeros(K*P);served=np.zeros(K*P);inventory=np.zeros(K*P)
        for step in range(H):
            if step==0:
                prod=np.repeat(qs,P,axis=0);orders=np.repeat(rs,P)
            else:
                ip=rollout.fg.sum(axis=2)+rollout.fg_wip
                expected=mean if self.architecture=='MRP'else recent
                prod=np.maximum(0.,self.coverage_days*expected[None,:]-ip)
                if self.architecture=='Hybrid':prod=np.where(ip<=(self.coverage_days-1)*expected[None,:],prod,0.)
                deficit=np.maximum(0.,(p.supplier_lead+3)*mean.sum()-rollout.raw.sum(axis=1)-rollout.raw_pipeline.sum(axis=1))
                orders=50*np.ceil(deficit/50)
            rw,fw,sv,iv=model_step(rollout,orders,prod,np.tile(futures[:,step,:],(K,1)),p,np.tile(availability[:,step],K))
            raw_waste+=rw;fg_waste+=fw;served+=sv;inventory+=iv
        demand=futures.sum(axis=(1,2));service=(served.reshape(K,P)/demand[None,:]).mean(axis=1)
        loss=(raw_waste+fg_waste).reshape(K,P).mean(axis=1)
        stock=inventory.reshape(K,P).mean(axis=1)/H
        eligible=np.flatnonzero(service>=self.minimum_service)
        if len(eligible):chosen=int(eligible[np.argmin(loss[eligible]+.002*stock[eligible])])
        else:
            self.infeasible_forecasts+=1
            best=service.max();eligible=np.flatnonzero(service>=best-1e-9)
            chosen=int(eligible[np.argmin(loss[eligible]+.002*stock[eligible])])
        return Command(float(rs[chosen]),tuple(qs[chosen]),names[chosen])
    def decide(self,day):
        assert self.observation.as_of<day
        self.evaluations+=1;b=self.estimate(day);raw_order,q=self.base_order(b)
        if self.rule=='conventional':action=Command(raw_order,tuple(q),'maintain')
        elif self.rule=='expiry_heuristic':action=self.simple_heuristic(b,raw_order,q)
        elif self.rule=='lookahead':action=self.lookahead(b,raw_order,q,day)
        else:raise ValueError(self.rule)
        mean,_,_=self.forecast()
        next_estimate=b.copy()
        model_step(next_estimate,np.array([action.raw_order]),np.asarray(action.production)[None,:],mean[None,:],self.parameters,availability=.95)
        next_raw,next_q=self.base_order(next_estimate)
        next_action=self.simple_heuristic(next_estimate,next_raw,next_q)if self.rule=='expiry_heuristic'else Command(next_raw,tuple(next_q))
        plan={day:(action.production,action.raw_order),day+1:(next_action.production,next_action.raw_order)}
        changed=False
        for d in self.previous_plan.keys()&plan.keys():
            old=np.array([*self.previous_plan[d][0],self.previous_plan[d][1]])
            new=np.array([*plan[d][0],plan[d][1]])
            if np.max(np.abs(old-new))>.5:changed=True;break
        self.revisions+=int(changed);self.previous_plan=plan
        self.actions[action.label]+=1;self.commands[day]=action
        return action,b,int(changed)
