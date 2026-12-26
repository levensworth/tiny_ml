from __future__ import annotations

from tiny_ml.domain.ndp import SeedSpec
from tiny_ml.sim.dummy_engine import DummyNdpEngine
from tiny_ml.sim.growth_lab import GrowthLab


def test_growth_lab_collects_seed_plus_one_snapshot_per_cycle() -> None:
    engine = DummyNdpEngine()
    trace = GrowthLab().develop(
        engine,
        SeedSpec(n_nodes=1, embedding_dim=1),
        cycles=4,
    )
    assert len(trace.snapshots) == 5
    assert [snapshot.cycle for snapshot in trace.snapshots] == [0, 1, 2, 3, 4]
    assert trace.snapshots[0].n_nodes == 1
    assert trace.final_state.cycle == 4
    assert trace.final_state.snapshot.n_nodes == 5


def test_growth_lab_records_replication_events_after_seed() -> None:
    trace = GrowthLab().develop(
        DummyNdpEngine(),
        SeedSpec(n_nodes=1, embedding_dim=1),
        cycles=2,
    )
    assert trace.events[0] is None
    assert trace.events[1] is not None
    assert trace.events[1].new_node_ids == (1,)
    assert trace.events[2] is not None
    assert trace.events[2].new_node_ids == (2,)
