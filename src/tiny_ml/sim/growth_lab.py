from __future__ import annotations

from tiny_ml.domain.interfaces import INdpEngine
from tiny_ml.domain.ndp import DevelopmentTrace, SeedSpec


class GrowthLab:
    def develop(
        self,
        engine: INdpEngine,
        seed_spec: SeedSpec,
        cycles: int,
    ) -> DevelopmentTrace:
        if cycles < 0:
            raise ValueError("cycles must be >= 0")

        state = engine.seed(seed_spec)
        snapshots = [engine.snapshot(state)]
        events = [state.last_event]
        for _ in range(cycles):
            state = engine.grow_step(state)
            snapshots.append(engine.snapshot(state))
            events.append(state.last_event)
        return DevelopmentTrace(
            snapshots=tuple(snapshots),
            events=tuple(events),
            final_state=state,
        )
