from __future__ import annotations

from tiny_ml.sim.tasks.cartpole import CartPoleTask


def test_cartpole_spec_matches_four_observations_and_two_actions() -> None:
    task = CartPoleTask()
    try:
        spec = task.spec()
        assert spec.observation_dim == 4
        assert spec.action_dim == 2
        assert spec.min_nodes == 6
    finally:
        task.close()


def test_cartpole_reset_returns_a_four_dimensional_observation() -> None:
    task = CartPoleTask()
    try:
        observation = task.reset(seed=0)
        assert len(observation) == 4
        result = task.step(0)
        assert len(result.observation) == 4
        assert result.reward == 1.0
    finally:
        task.close()


def test_cartpole_decode_uses_argmax() -> None:
    task = CartPoleTask()
    try:
        assert task.decode((-0.5, 0.2)) == 1
        assert task.decode((0.3, 0.1)) == 0
    finally:
        task.close()
