from __future__ import annotations

from tiny_ml.domain.ndp import SeedSpec
from tiny_ml.sim.dummy_engine import DummyNdpEngine
from tiny_ml.sim.harness import TaskHarness
from tiny_ml.sim.tasks.cartpole import CartPoleTask
from tiny_ml.sim.tasks.transport import TransportTask
from tiny_ml.sim.tasks.xor import XorTask


def test_harness_skips_undersized_xor_graphs_and_returns_size_penalty() -> None:
    report = TaskHarness().evaluate(
        DummyNdpEngine(grow=False),
        XorTask(),
        SeedSpec(n_nodes=1, embedding_dim=1),
        cycles=4,
        env_seed=0,
    )
    assert report.skipped_undersized is True
    assert report.n_nodes == 1
    assert report.fitness == -3.0
    assert report.query_traces == ()


def test_harness_scores_xor_with_four_persisted_queries() -> None:
    report = TaskHarness().evaluate(
        DummyNdpEngine(),
        XorTask(),
        SeedSpec(n_nodes=1, embedding_dim=1),
        cycles=4,
        env_seed=0,
    )
    assert report.skipped_undersized is False
    assert report.n_nodes == 5
    assert len(report.query_traces) == 4
    assert report.fitness == float(sum(trace.reward for trace in report.query_traces))
    assert 0.0 <= report.fitness <= 4.0
    first = report.query_traces[0]
    second = report.query_traces[1]
    assert first.observation == (0.0, 0.0)
    assert second.observation == (0.0, 1.0)
    assert second.activations != tuple(0.0 for _ in second.activations)


def test_harness_runs_one_cartpole_episode_with_dummy_engine() -> None:
    task = CartPoleTask()
    try:
        report = TaskHarness().evaluate(
            DummyNdpEngine(),
            task,
            SeedSpec(n_nodes=1, embedding_dim=5),
            cycles=5,
            env_seed=0,
        )
    finally:
        task.close()
    assert report.skipped_undersized is False
    assert report.n_nodes == 6
    assert len(report.episode_traces) == 1
    assert report.fitness == report.episode_traces[0].total_reward
    assert report.fitness > 0.0


def test_harness_runs_one_transport_episode_with_dummy_engine() -> None:
    task = TransportTask()
    report = TaskHarness().evaluate(
        DummyNdpEngine(),
        task,
        SeedSpec(n_nodes=1, embedding_dim=5),
        cycles=31,
        env_seed=0,
    )
    assert report.skipped_undersized is False
    assert report.n_nodes == 32
    assert len(report.episode_traces) == 1
    assert report.fitness == report.episode_traces[0].total_reward
