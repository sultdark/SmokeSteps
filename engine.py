"""Camera-independent session aggregation; timestamps are UTC Unix seconds."""
from collections import deque
from dataclasses import dataclass


@dataclass
class Session:
    start: float
    last: float
    puffs: int
    score_sum: float
    mode: str
    db_id: int | None = None

    @property
    def score(self):
        return self.score_sum / self.puffs


class SessionEngine:
    """Repeated hand-to-mouth events are candidates, not proven cigarettes.

    A held gesture produces at most one puff. Loss of tracking is unknown,
    never a release. Mode changes and monitoring interruptions close sessions.
    """
    def __init__(self, save, idle=180.0, window=120.0, required=3):
        self.save = save
        self.idle, self.window, self.required = idle, window, required
        self.pending = deque()
        self.active = None
        self.mode = None
        self.entered = None
        self.released = None
        self.latched = False
        self.last_puff = float('-inf')
        self.last_t = None

    def update(self, t, near, score=0.0, mode='possible'):
        if self.last_t is not None and (t < self.last_t or t - self.last_t > 5):
            self.finish('tracking interrupted')
        self.last_t = t
        if self.mode is not None and self.mode != mode:
            self.finish('detector changed')
        self.mode = mode
        if self.active and t - self.active.last > self.idle:
            self.finish('inactivity')
            self.mode = mode
        while self.pending and t - self.pending[0][0] > self.window:
            self.pending.popleft()
        if near is None:
            # Missing observations cannot form a continuous dwell or release.
            self.entered = self.released = None
            return
        if near:
            self.released = None
            if self.entered is None:
                self.entered = t
            if not self.latched and t - self.entered >= .6:
                self.latched = True
                if t - self.last_puff >= 4 - 1e-6:
                    self.last_puff = t
                    self._puff(t, score, mode)
        else:
            self.entered = None
            if self.released is None:
                self.released = t
            if t - self.released >= .6:
                self.latched = False

    def _puff(self, t, score, mode):
        if self.active:
            self.active.last = t
            self.active.puffs += 1
            self.active.score_sum += score
            self.save(self.active, 'active')
            return
        self.pending.append((t, score))
        if len(self.pending) >= self.required:
            self.active = Session(self.pending[0][0], t, len(self.pending),
                                  sum(s for _, s in self.pending), mode)
            self.pending.clear()
            self.save(self.active, 'active')

    def finish(self, reason='stopped'):
        if self.active:
            self.save(self.active, reason)
        self.active = None
        self.pending.clear()
        self.entered = self.released = None
        self.latched = False
        self.last_puff = float('-inf')

