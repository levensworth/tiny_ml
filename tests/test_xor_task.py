from __future__ import annotations

from tiny_ml.sim.tasks.xor import XOR_INPUTS, XOR_TARGETS, XorTask


def test_xor_truth_table_has_four_queries() -> None:
    assert XOR_INPUTS == ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))
    assert XOR_TARGETS == (0, 1, 1, 0)


def test_xor_spec_matches_two_inputs_and_two_outputs() -> None:
    spec = XorTask().spec()
    assert spec.observation_dim == 2
    assert spec.action_dim == 2
    assert spec.min_nodes == 4


def test_xor_episode_walks_the_truth_table_and_scores_correct_actions() -> None:
    task = XorTask()
    observation = task.reset(seed=0)
    rewards: list[float] = []
    for expected, next_inputs in zip(XOR_TARGETS, XOR_INPUTS, strict=True):
        assert observation == next_inputs
        result = task.step(expected)
        rewards.append(result.reward)
        observation = result.observation
    assert rewards == [1.0, 1.0, 1.0, 1.0]
    assert result.terminated is True


def test_xor_decode_uses_argmax_of_two_outputs() -> None:
    task = XorTask()
    assert task.decode((0.1, 0.9)) == 1
    assert task.decode((0.4, -0.2)) == 0
