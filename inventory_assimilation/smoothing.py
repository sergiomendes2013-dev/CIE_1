"""Production-order EWMA; procurement batches and physical model are unchanged."""
import numpy as np
from factory import Command
from twin import Twin

class SmoothedTwin(Twin):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.alpha=float(self.config.get('order_alpha',.5))
        assert 0<self.alpha<=1
        self.last_released_production=None
        self.commit_next=False
        self.committed_days=0

    def decide(self,day):
        self.commit_next=True
        answer=super().decide(day)
        assert not self.commit_next
        return answer

    def simple_heuristic(self,b,raw_order,q):
        action=super().simple_heuristic(b,raw_order,q)
        production=np.asarray(action.production,float)
        if self.last_released_production is not None:
            production=self.alpha*production+(1-self.alpha)*self.last_released_production
        mean,_,_=self.forecast()
        limit=np.maximum(0.,max(7.,self.coverage_days+3)*mean-(b.fg.sum(axis=2)[0]+b.fg_wip[0]))
        production=np.minimum(production,limit)
        if self.commit_next:
            self.last_released_production=production.copy()
            self.committed_days+=1
            self.commit_next=False
        return Command(action.raw_order,tuple(production),'heuristic')
