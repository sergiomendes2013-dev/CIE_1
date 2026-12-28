"""Hidden factory dynamics and the measurement boundary. No controller imports."""
from dataclasses import dataclass
from collections import deque
import math
import numpy as np

@dataclass(frozen=True)
class Parameters:
    raw_life: int=10
    fg_life: int=21
    capacity: float=65/.75
    supplier_lead: int=3
    production_lead: int=1

@dataclass(frozen=True)
class Command:
    raw_order: float
    production: tuple
    label: str='maintain'

@dataclass(frozen=True)
class Snapshot:
    as_of: int
    raw_lots: tuple  # (expiry day, measured volume)
    fg_lots: tuple
    raw_orders: tuple  # promised dates only, never hidden actual arrival dates
    wip: tuple

@dataclass(frozen=True)
class DayShock:
    demand: tuple
    supplier_delay: int
    availability: float

class Store:
    def __init__(self): self.lots=deque();self.quantity=0.
    def receive(self,expiry,q):
        if q<=1e-9:return
        if self.lots and self.lots[-1][0]==expiry:
            self.lots[-1][1]+=q
        else:self.lots.append([expiry,float(q)])
        self.quantity+=q
    def issue(self,q):
        remaining=min(max(0.,q),self.quantity);taken=remaining
        while remaining>1e-9 and self.lots:
            take=min(remaining,self.lots[0][1]);self.lots[0][1]-=take;remaining-=take;self.quantity-=take
            if self.lots[0][1]<1e-9:self.lots.popleft()
        self.quantity=max(0.,self.quantity)
        return taken-remaining
    def expire(self,t):
        wasted=0.
        while self.lots and self.lots[0][0]<=t:
            _,q=self.lots.popleft();wasted+=q;self.quantity-=q
        self.quantity=max(0.,self.quantity)
        return wasted

class Factory:
    """The only actor that owns true stock, actual supplier dates and realized events."""
    def __init__(self,p):
        self.parameters=p;self.raw=Store();self.finished=[Store(),Store()]
        self.raw.receive(p.raw_life-1,195.)
        for s,q in zip(self.finished,[120.,75.]):s.receive(p.fg_life-1,q)
        self._supplier_orders=[]  # actual due, promised due, volume
        self._wip=[];self.max_mass_error=0.
    def physical_mass(self):return self.raw.quantity+sum(s.quantity for s in self.finished)+sum(q for _,_,q in self._wip)
    def public_snapshot(self,t):
        return Snapshot(t,tuple(tuple(x)for x in self.raw.lots),tuple(tuple(tuple(x)for x in s.lots)for s in self.finished),
            tuple((promised,q)for actual,promised,q in self._supplier_orders),tuple(self._wip))
    def step(self,t,command,shock):
        p=self.parameters;opening=self.physical_mass();raw_received=0.
        remaining=[]
        for actual,promised,q in self._supplier_orders:
            if actual<=t:self.raw.receive(t+p.raw_life-1,q);raw_received+=q
            else:remaining.append((actual,promised,q))
        self._supplier_orders=remaining
        remaining=[]
        for due,i,q in self._wip:
            if due<=t:self.finished[i].receive(t+p.fg_life-1,q)
            else:remaining.append((due,i,q))
        self._wip=remaining
        if command.raw_order>1e-9:
            promised=t+p.supplier_lead
            self._supplier_orders.append((promised+shock.supplier_delay,promised,command.raw_order))
        requested=np.maximum(0,np.asarray(command.production,float))
        feasible=min(float(requested.sum()),self.raw.quantity,p.capacity*shock.availability)
        launched=requested*(feasible/requested.sum())if requested.sum()>0 else np.zeros(2)
        consumed=self.raw.issue(float(launched.sum()))
        assert abs(consumed-launched.sum())<1e-6
        for i,q in enumerate(launched):
            if q>1e-9:self._wip.append((t+p.production_lead,i,float(q)))
        demand=np.asarray(shock.demand,float)
        served=np.array([s.issue(float(d))for s,d in zip(self.finished,demand)])
        raw_waste=self.raw.expire(t)
        fg_waste=sum(s.expire(t)for s in self.finished)
        error=abs(opening+raw_received-served.sum()-raw_waste-fg_waste-self.physical_mass())
        self.max_mass_error=max(self.max_mass_error,error)
        assert error<1e-6 and (served<=demand+1e-9).all()
        return {'demand':float(demand.sum()),'served':float(served.sum()),'raw_received':raw_received,
            'raw_waste':raw_waste,'fg_waste':fg_waste,'inventory':self.raw.quantity+sum(s.quantity for s in self.finished),
            'requested':float(requested.sum()),'launched':float(launched.sum()),'capacity':p.capacity*shock.availability,
            'rejected_volume':float(requested.sum()-launched.sum()),'raw_onhand':self.raw.quantity,
            'fg_onhand':sum(s.quantity for s in self.finished),'wip':sum(q for _,_,q in self._wip)}

class Sensors:
    """Packets are immutable observations with explicitly delayed delivery."""
    def __init__(self,interval=1,delay=0,error_cv=0.):
        self.interval=interval;self.delay=delay;self.error_cv=error_cv;self._queue=[]
    def measure(self,snapshot,normal_errors):
        sig=math.sqrt(math.log1p(self.error_cv**2))
        multipliers=np.exp(sig*np.asarray(normal_errors)-.5*sig*sig)
        return Snapshot(snapshot.as_of,tuple((e,q*multipliers[0])for e,q in snapshot.raw_lots),
            tuple(tuple((e,q*multipliers[i+1])for e,q in lots)for i,lots in enumerate(snapshot.fg_lots)),
            snapshot.raw_orders,snapshot.wip)
    def publish(self,snapshot,normal_errors):
        if (snapshot.as_of+1)%self.interval==0:
            self._queue.append((snapshot.as_of+1+self.delay,self.measure(snapshot,normal_errors)))
    def deliver(self,decision_day):
        ready=[s for delivery,s in self._queue if delivery<=decision_day]
        self._queue=[(delivery,s)for delivery,s in self._queue if delivery>decision_day]
        assert all(s.as_of<decision_day for s in ready)
        return ready
