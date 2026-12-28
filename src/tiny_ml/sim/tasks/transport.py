from __future__ import annotations

import random

from tiny_ml.domain.interfaces import ICollectiveTask
from tiny_ml.domain.ndp import (
    Action,
    ActionKind,
    CollectiveStepResult,
    Observation,
    Outputs,
    TaskKind,
    TaskSpec,
)

GRID_SIZE = 16
N_AGENTS = 20
N_FOOD = 3
NEST_SIZE = 3
MAX_STEPS = 200
PUSH_THRESHOLD = 2
FOOD_PROGRESS_REWARD = 0.05
TOUCH_REWARD = 0.05

NEST_ROW_START = 1
NEST_COL_START = 1

OBS_DIM = 26
ACTION_DIM = 4

# Neighborhood offsets: N, NE, E, SE, S, SW, W, NW
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)

TRANSPORT_SPEC = TaskSpec(
    name="transport",
    observation_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    action_kind=ActionKind.DISCRETE,
    min_nodes=30,
    kind=TaskKind.COLLECTIVE,
)

BUTTON_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),  # up
    (1, 0),  # down
    (0, -1),  # left
    (0, 1),  # right
)


def _is_wall(row: int, col: int) -> bool:
    return row <= 0 or row >= GRID_SIZE - 1 or col <= 0 or col >= GRID_SIZE - 1


def _in_nest(row: int, col: int) -> bool:
    return (
        NEST_ROW_START <= row < NEST_ROW_START + NEST_SIZE
        and NEST_COL_START <= col < NEST_COL_START + NEST_SIZE
    )


def _action_to_delta(action: Action) -> tuple[int, int]:
    if not isinstance(action, tuple) or len(action) != ACTION_DIM:
        raise TypeError("transport actions must be a 4-tuple of button presses")
    pressed = tuple(1 if float(bit) > 0.0 else 0 for bit in action)
    dy = 0
    dx = 0
    if pressed[0]:
        dy -= 1
    if pressed[1]:
        dy += 1
    if pressed[2]:
        dx -= 1
    if pressed[3]:
        dx += 1
    if pressed[0] and pressed[1]:
        dy = 0
    if pressed[2] and pressed[3]:
        dx = 0
    return (dy, dx)


def _mean_food_distance(food: tuple[tuple[int, int], ...]) -> float:
    if not food:
        return 0.0
    total = 0.0
    for row, col in food:
        best = min(
            abs(row - nest_row) + abs(col - nest_col)
            for nest_row in range(NEST_ROW_START, NEST_ROW_START + NEST_SIZE)
            for nest_col in range(NEST_COL_START, NEST_COL_START + NEST_SIZE)
        )
        total += float(best)
    return total / len(food)


class TransportTask(ICollectiveTask):
    def __init__(
        self,
        *,
        grid_size: int = GRID_SIZE,
        n_agents: int = N_AGENTS,
        n_food: int = N_FOOD,
        max_steps: int = MAX_STEPS,
        push_threshold: int = PUSH_THRESHOLD,
    ) -> None:
        self._grid_size = grid_size
        self._n_agents = n_agents
        self._n_food = n_food
        self._max_steps = max_steps
        self._push_threshold = push_threshold
        self._rng = random.Random(0)
        self._agents: list[tuple[int, int]] = []
        self._food: list[tuple[int, int]] = []
        self._delivered: set[tuple[int, int]] = set()
        self._step_count = 0
        self._prev_mean_dist = 0.0

    def spec(self) -> TaskSpec:
        return TRANSPORT_SPEC

    def n_agents(self) -> int:
        return self._n_agents

    def reset(self, seed: int | None) -> tuple[Observation, ...]:
        self._rng = random.Random(0 if seed is None else seed)
        self._agents = []
        self._food = []
        self._delivered = set()
        self._step_count = 0

        occupied: set[tuple[int, int]] = set()
        nest_cells = {
            (row, col)
            for row in range(NEST_ROW_START, NEST_ROW_START + NEST_SIZE)
            for col in range(NEST_COL_START, NEST_COL_START + NEST_SIZE)
        }
        for _ in range(self._n_agents):
            while True:
                row = self._rng.randint(1, self._grid_size - 2)
                col = self._rng.randint(1, self._grid_size - 2)
                if (row, col) not in occupied and (row, col) not in nest_cells:
                    occupied.add((row, col))
                    self._agents.append((row, col))
                    break

        for _ in range(self._n_food):
            while True:
                row = self._rng.randint(1, self._grid_size - 2)
                col = self._rng.randint(1, self._grid_size - 2)
                if (row, col) not in occupied:
                    occupied.add((row, col))
                    self._food.append((row, col))
                    break

        active_food = tuple(self._active_food())
        self._prev_mean_dist = _mean_food_distance(active_food)
        return tuple(self._observe(index) for index in range(self._n_agents))

    def step(self, actions: tuple[Action, ...]) -> CollectiveStepResult:
        if len(actions) != self._n_agents:
            raise ValueError(
                f"transport step expects {self._n_agents} actions, got {len(actions)}"
            )

        deltas = tuple(_action_to_delta(action) for action in actions)
        dist_before = _mean_food_distance(tuple(self._active_food()))
        delivered_before = len(self._delivered)
        touches_before = self._touching_agents()

        self._apply_food_pushes(deltas)
        self._apply_agent_moves(deltas)
        self._mark_delivered()

        food_after = self._active_food()
        dist_after = _mean_food_distance(tuple(food_after))
        new_touches = self._touching_agents() - touches_before

        reward = float(len(self._delivered) - delivered_before)
        reward += FOOD_PROGRESS_REWARD * (dist_before - dist_after)
        reward += TOUCH_REWARD * float(len(new_touches))

        self._step_count += 1
        truncated = self._step_count >= self._max_steps
        terminated = len(food_after) == 0

        if truncated and not terminated:
            reward -= 0.5 * float(len(food_after))

        return CollectiveStepResult(
            observations=tuple(self._observe(index) for index in range(self._n_agents)),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )

    def decode(self, outputs: Outputs) -> Action:
        if len(outputs) != ACTION_DIM:
            raise ValueError(
                f"transport decode expects {ACTION_DIM} outputs, got {len(outputs)}"
            )
        return tuple(1 if outputs[index] > 0.0 else 0 for index in range(ACTION_DIM))

    def agent_positions(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._agents)

    def food_positions(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._food)

    def food_delivered(self) -> tuple[bool, ...]:
        return tuple(
            position in self._delivered or _in_nest(position[0], position[1])
            for position in self._food
        )

    def grid_size(self) -> int:
        return self._grid_size

    def load_state(
        self,
        *,
        agents: tuple[tuple[int, int], ...],
        food: tuple[tuple[int, int], ...],
    ) -> tuple[Observation, ...]:
        if len(agents) != self._n_agents:
            raise ValueError("agent count mismatch in load_state")
        self._agents = list(agents)
        self._food = list(food)
        self._delivered = set()
        self._step_count = 0
        self._prev_mean_dist = _mean_food_distance(tuple(self._active_food()))
        return tuple(self._observe(index) for index in range(self._n_agents))

    def _touching_agents(self) -> set[int]:
        food_cells = tuple(self._active_food())
        touching: set[int] = set()
        for agent_index, (row, col) in enumerate(self._agents):
            for food_row, food_col in food_cells:
                if max(abs(row - food_row), abs(col - food_col)) == 1:
                    touching.add(agent_index)
                    break
        return touching

    def _active_food(self) -> list[tuple[int, int]]:
        return [
            position
            for position in self._food
            if position not in self._delivered and not _in_nest(position[0], position[1])
        ]

    def _observe(self, agent_index: int) -> Observation:
        row, col = self._agents[agent_index]
        values: list[float] = [
            row / (self._grid_size - 1),
            col / (self._grid_size - 1),
        ]
        agent_cells = {self._agents[index] for index in range(self._n_agents) if index != agent_index}
        food_cells = set(self._active_food())
        for d_row, d_col in NEIGHBOR_OFFSETS:
            n_row, n_col = row + d_row, col + d_col
            values.append(1.0 if (n_row, n_col) in agent_cells else 0.0)
            values.append(1.0 if (n_row, n_col) in food_cells else 0.0)
            values.append(1.0 if _in_nest(n_row, n_col) else 0.0)
        if len(values) != OBS_DIM:
            raise RuntimeError(f"observation length {len(values)} != {OBS_DIM}")
        return tuple(values)

    def _push_face_cells(self, f_row: int, f_col: int, d_row: int, d_col: int) -> set[tuple[int, int]]:
        """Cells on the side of the food opposite to movement direction d."""
        face: set[tuple[int, int]] = set()
        if d_row != 0:
            for offset_col in (-1, 0, 1):
                face.add((f_row - d_row, f_col + offset_col))
        if d_col != 0:
            for offset_row in (-1, 0, 1):
                face.add((f_row + offset_row, f_col - d_col))
        return face

    def _apply_food_pushes(self, deltas: tuple[tuple[int, int], ...]) -> None:
        occupied = self._occupied_cells(exclude_food_index=None)
        for food_index, (f_row, f_col) in enumerate(self._food):
            if (f_row, f_col) in self._delivered or _in_nest(f_row, f_col):
                continue
            for d_row, d_col in BUTTON_DELTAS:
                face = self._push_face_cells(f_row, f_col, d_row, d_col)
                pushers = 0
                for agent_index, (a_row, a_col) in enumerate(self._agents):
                    if (a_row, a_col) in face and deltas[agent_index] == (d_row, d_col):
                        pushers += 1
                if pushers < self._push_threshold:
                    continue
                dest = (f_row + d_row, f_col + d_col)
                if _is_wall(dest[0], dest[1]):
                    continue
                if dest in occupied:
                    continue
                self._food[food_index] = dest
                occupied = self._occupied_cells(exclude_food_index=None)
                break

    def _apply_agent_moves(self, deltas: tuple[tuple[int, int], ...]) -> None:
        for agent_index in range(self._n_agents):
            d_row, d_col = deltas[agent_index]
            if d_row == 0 and d_col == 0:
                continue
            row, col = self._agents[agent_index]
            dest = (row + d_row, col + d_col)
            if _is_wall(dest[0], dest[1]):
                continue
            if dest in self._blocking_cells(agent_index):
                continue
            self._agents[agent_index] = dest

    def _blocking_cells(self, moving_agent: int) -> set[tuple[int, int]]:
        blocked = set(self._food)
        for index, position in enumerate(self._agents):
            if index != moving_agent:
                blocked.add(position)
        return blocked

    def _occupied_cells(self, exclude_food_index: int | None) -> set[tuple[int, int]]:
        occupied = set(self._agents)
        for index, position in enumerate(self._food):
            if index == exclude_food_index:
                continue
            if position in self._delivered or _in_nest(position[0], position[1]):
                continue
            occupied.add(position)
        return occupied

    def _mark_delivered(self) -> None:
        for position in self._food:
            if _in_nest(position[0], position[1]):
                self._delivered.add(position)