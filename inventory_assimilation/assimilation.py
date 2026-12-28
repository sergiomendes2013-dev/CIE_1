"""Fixed-gain age-cohort assimilation using only received packets and past reports."""
import numpy as np
from factory import Snapshot, Command
from twin import Twin


class AssimilatingTwin(Twin):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gain = float(self.config.get('measurement_gain', 1.0))
        if not 0 < self.gain <= 1:
            raise ValueError('measurement_gain must lie in (0, 1]')

    def observe(self, packet):
        if self.gain == 1.0:
            return super().observe(packet)
        # Packets arrive before a decision; reports through packet.as_of are available.
        reference_day = packet.as_of + 1
        prior = super().estimate(reference_day)
        super().observe(packet)
        measured = super().estimate(reference_day)
        raw = (1-self.gain)*prior.raw + self.gain*measured.raw
        fg = (1-self.gain)*prior.fg + self.gain*measured.fg
        # Exact pipeline/WIP records are refreshed, not filtered. Expiry classes retain
        # their absolute dates. An absent measured cohort is a zero measurement.
        raw_lots = tuple((reference_day+i, float(q)) for i, q in enumerate(raw[0]) if q > 0)
        fg_lots = tuple(tuple((reference_day+i, float(q)) for i, q in enumerate(store) if q > 0)
                        for store in fg[0])
        self.observation = Snapshot(packet.as_of, raw_lots, fg_lots, packet.raw_orders, packet.wip)

    def simple_heuristic(self, b, raw_order, q):
        # Defaults reproduce the original heuristic. Configurable values support
        # prespecified one-factor-at-a-time sensitivity checks.
        window = int(self.config.get('risk_window_days', 3))
        allowance = float(self.config.get('risk_allowance_days', 2.0))
        if window == 3 and allowance == 2.0:
            return super().simple_heuristic(b, raw_order, q)
        mean, _, _ = self.forecast()
        raw_at_risk = b.raw[0, :min(window, self.parameters.raw_life)].sum()
        extra = max(0.0, raw_at_risk-allowance*mean.sum())
        q = q + extra*mean/mean.sum()
        maximum = np.maximum(0.0, max(7.0, self.coverage_days+3)*mean
                             - (b.fg.sum(axis=2)[0]+b.fg_wip[0]))
        q = np.minimum(q, maximum)
        if b.raw.sum() > mean.sum()*self.parameters.raw_life:
            raw_order = 0.0
        return Command(raw_order, tuple(q), 'heuristic')


class SmoothedAssimilatingTwin(AssimilatingTwin):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha=float(self.config.get('order_alpha',1.0))
        self.last_released_production=None
        self.commit_next=False

    def decide(self, day):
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
            self.commit_next=False
        return Command(action.raw_order,tuple(production),'heuristic')


class WeeklyUseTwin(AssimilatingTwin):
    """Receives daily packets, accepts only the packets the weekly sensor publishes."""
    def observe(self,packet):
        if (packet.as_of+1)%7==0:
            return super().observe(packet)
