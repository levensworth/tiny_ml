from __future__ import annotations

import gymnasium as gym

from tiny_ml.domain.interfaces import ITask
from tiny_ml.domain.ndp import (
    Action,
    ActionKind,
    Observation,
    Outputs,
    StepResult,
    TaskKind,
    TaskSpec,
)

CARTPOLE_SPEC = TaskSpec(
    name="cartpole",
    observation_dim=4,
    action_dim=2,
    action_kind=ActionKind.DISCRETE,
    min_nodes=6,
    kind=TaskKind.EPISODE,
)


def _as_observation(raw: object) -> Observation:
    values = tuple(float(value) for value in raw)  # type: ignore[arg-type]
    if len(values) != CARTPOLE_SPEC.observation_dim:
        raise ValueError(
            f"CartPole observation dim {len(values)} != {CARTPOLE_SPEC.observation_dim}"
        )
    return values


class CartPoleTask(ITask):
    def __init__(self) -> None:
        self._env = gym.make("CartPole-v1")

    def spec(self) -> TaskSpec:
        return CARTPOLE_SPEC

    def reset(self, seed: int | None) -> Observation:
        observation, _info = self._env.reset(seed=seed)
        return _as_observation(observation)

    def step(self, action: Action) -> StepResult:
        if not isinstance(action, int):
            raise TypeError("CartPole actions must be discrete integers")
        observation, reward, terminated, truncated, _info = self._env.step(action)
        return StepResult(
            observation=_as_observation(observation),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )

    def decode(self, outputs: Outputs) -> Action:
        if len(outputs) != CARTPOLE_SPEC.action_dim:
            raise ValueError(
                f"CartPole decode expects {CARTPOLE_SPEC.action_dim} outputs, got {len(outputs)}"
            )
        return max(range(len(outputs)), key=lambda index: outputs[index])

    def close(self) -> None:
        self._env.close()
