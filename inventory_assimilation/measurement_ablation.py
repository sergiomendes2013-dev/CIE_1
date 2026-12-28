"""Change only which stock categories have quantity measurement noise."""
import math
import numpy as np
from factory import Sensors, Snapshot

class ScopedSensors(Sensors):
    def __init__(self, interval=1, delay=0, error_cv=0., scope='all'):
        super().__init__(interval,delay,error_cv)
        if scope not in ['all','raw_only','finished_only']:
            raise ValueError(scope)
        self.scope=scope

    def measure(self, snapshot, normal_errors):
        sig=math.sqrt(math.log1p(self.error_cv**2))
        mask={'all':np.ones(3),'raw_only':np.array([1.,0.,0.]),
              'finished_only':np.array([0.,1.,1.])}[self.scope]
        s=sig*mask
        multipliers=np.exp(s*np.asarray(normal_errors)-.5*s*s)
        return Snapshot(snapshot.as_of,tuple((e,q*multipliers[0])for e,q in snapshot.raw_lots),
                        tuple(tuple((e,q*multipliers[i+1])for e,q in lots)for i,lots in enumerate(snapshot.fg_lots)),
                        snapshot.raw_orders,snapshot.wip)
