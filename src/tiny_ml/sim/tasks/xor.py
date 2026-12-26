from __future__ import annotations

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

XOR_INPUTS: tuple[Observation, ...] = (
    (0.0, 0.0),
    (0.0, 1.0),
    (1.0, 0.0),
    (1.0, 1.0),
)
XOR_TARGETS: tuple[int, ...] = (0, 1, 1, 0)

XOR_SPEC = TaskSpec(
    name="xor",
    observation_dim=2,
    action_dim=2,
    action_kind=ActionKind.DISCRETE,
    min_nodes=4,
    kind=TaskKind.QUERY,
)


class XorTask(ITask):
    def __init__(self) -> None:
        self._index = 0
        self._done = True

    def spec(self) -> TaskSpec:
        return XOR_SPEC

    def reset(self, seed: int | None) -> Observation:
        del seed
        self._index = 0
        self._done = False
        return XOR_INPUTS[0]

    def step(self, action: Action) -> StepResult:
        if self._done:
            raise RuntimeError("XOR episode is finished; call reset() first")
        if not isinstance(action, int):
            raise TypeError("XOR actions must be discrete integers")

        expected = XOR_TARGETS[self._index]
        reward = 1.0 if action == expected else 0.0
        self._index += 1
        terminated = self._index >= len(XOR_INPUTS)
        self._done = terminated
        observation = XOR_INPUTS[0] if terminated else XOR_INPUTS[self._index]
        return StepResult(
            observation=observation,
            reward=reward,
            terminated=terminated,
            truncated=False,
        )

    def decode(self, outputs: Outputs) -> Action:
        if len(outputs) != XOR_SPEC.action_dim:
            raise ValueError(
                f"XOR decode expects {XOR_SPEC.action_dim} outputs, got {len(outputs)}"
            )
        return max(range(len(outputs)), key=lambda index: outputs[index])

    def expected_at(self, index: int) -> int:
        return XOR_TARGETS[index]
