from __future__ import annotations

from tiny_ml.sim.tasks.transport import (
    ACTION_DIM,
    N_AGENTS,
    OBS_DIM,
    TRANSPORT_SPEC,
    TransportTask,
    _action_to_delta,
)


def test_transport_spec_matches_collective_io() -> None:
    spec = TRANSPORT_SPEC
    assert spec.name == "transport"
    assert spec.observation_dim == OBS_DIM
    assert spec.action_dim == ACTION_DIM
    assert spec.observation_dim == 28
    assert spec.min_nodes == 32
    assert spec.kind.value == "collective"


def test_reset_returns_twenty_local_observations() -> None:
    task = TransportTask()
    observations = task.reset(seed=0)
    assert len(observations) == N_AGENTS
    assert all(len(observation) == OBS_DIM for observation in observations)


def test_decode_allows_combined_directions_and_cancels_opposites() -> None:
    task = TransportTask()
    assert task.decode((1.0, 0.0, 1.0, 0.0)) == (1, 0, 1, 0)
    assert _action_to_delta((1, 1, 0, 0)) == (0, 0)
    assert _action_to_delta((0, 0, 1, 0)) == (0, -1)
    assert _action_to_delta((1, 0, 1, 0)) == (-1, -1)


def test_one_agent_cannot_push_food() -> None:
    task = TransportTask(n_agents=2, n_food=1)
    task.load_state(
        agents=((5, 4), (10, 10)),
        food=((5, 5),),
    )
    result = task.step(((0, 0, 0, 1), (0, 0, 0, 0)))
    assert task.food_positions() == ((5, 5),)
    assert result.reward < 1.0


def test_two_aligned_agents_can_push_food() -> None:
    task = TransportTask(n_agents=2, n_food=1)
    task.load_state(
        agents=((5, 4), (4, 4)),
        food=((5, 5),),
    )
    result = task.step(((0, 0, 0, 1), (0, 0, 0, 1)))
    assert task.food_positions() == ((5, 6),)


def test_food_in_nest_scores() -> None:
    task = TransportTask(n_agents=1, n_food=1)
    task.load_state(agents=((8, 8),), food=((2, 2),))
    result = task.step(((0, 0, 0, 0),))
    assert result.reward >= 1.0
    assert result.terminated is True


def test_moving_food_without_delivery_gives_no_reward() -> None:
    task = TransportTask(n_agents=2, n_food=1)
    task.load_state(agents=((5, 6), (4, 6)), food=((5, 5),))
    result = task.step(((0, 0, 1, 0), (0, 0, 1, 0)))
    assert task.food_positions() == ((5, 4),)
    assert result.reward == 0.0


def test_touching_food_gives_no_reward() -> None:
    task = TransportTask(n_agents=1, n_food=1)
    task.load_state(agents=((5, 3),), food=((5, 5),))
    result = task.step(((0, 0, 0, 1),))
    assert task.agent_positions() == ((5, 4),)
    assert result.reward == 0.0


def test_pushing_food_into_nest_gives_exactly_one() -> None:
    task = TransportTask(n_agents=2, n_food=1)
    task.load_state(agents=((2, 5), (3, 5)), food=((2, 4),))
    result = task.step(((0, 0, 1, 0), (0, 0, 1, 0)))
    assert task.food_positions() == ((2, 3),)
    assert result.reward == 1.0
    assert result.terminated is True


def test_food_offset_appears_only_within_two_cells() -> None:
    task = TransportTask(n_agents=1, n_food=1)
    assert task.load_state(agents=((8, 8),), food=((6, 9),))[0][-2:] == (-1.0, 0.5)
    assert task.load_state(agents=((8, 8),), food=((10, 10),))[0][-2:] == (1.0, 1.0)
    assert task.load_state(agents=((8, 8),), food=((8, 11),))[0][-2:] == (0.0, 0.0)


def test_food_offset_reports_the_nearest_food() -> None:
    task = TransportTask(n_agents=1, n_food=2)
    observations = task.load_state(agents=((8, 8),), food=((10, 8), (8, 7)))
    assert observations[0][-2:] == (0.0, -0.5)


def test_food_never_spawns_in_the_nest() -> None:
    task = TransportTask()
    for seed in range(200):
        task.reset(seed)
        assert not any(task.food_delivered())


def test_delivered_food_blocks_its_nest_cell() -> None:
    task = TransportTask(n_agents=2, n_food=2)
    task.load_state(agents=((2, 5), (3, 5)), food=((2, 3), (2, 4)))
    task.step(((0, 0, 1, 0), (0, 0, 1, 0)))
    assert task.food_positions() == ((2, 3), (2, 4))


def test_timeout_truncates_episode() -> None:
    task = TransportTask(n_agents=1, n_food=1, max_steps=3)
    task.load_state(agents=((8, 8),), food=((8, 10),))
    last = None
    for _ in range(3):
        last = task.step(((0, 0, 0, 0),))
    assert last is not None
    assert last.truncated is True
    assert last.terminated is False