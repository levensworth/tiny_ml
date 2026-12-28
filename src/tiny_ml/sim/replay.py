from __future__ import annotations

from dataclasses import dataclass

from tiny_ml.domain.interfaces import INdpEngine
from tiny_ml.domain.ndp import Phenotype, PhenotypeRuntime, SeedSpec
from tiny_ml.sim.growth_lab import GrowthLab
from tiny_ml.sim.tasks.transport import (
    NEST_COL_START,
    NEST_ROW_START,
    NEST_SIZE,
    TransportTask,
)


@dataclass(frozen=True)
class TransportFrame:
    step: int
    agents: tuple[tuple[int, int], ...]
    food: tuple[tuple[int, int], ...]
    delivered: tuple[bool, ...]
    reward: float
    total_reward: float


@dataclass(frozen=True)
class TransportReplay:
    grid_size: int
    nest_row: int
    nest_col: int
    nest_size: int
    frames: tuple[TransportFrame, ...]
    fitness: float
    n_nodes: int
    skipped_undersized: bool


def record_transport_replay(
    engine: INdpEngine,
    task: TransportTask,
    seed_spec: SeedSpec,
    cycles: int,
    env_seed: int | None = None,
    growth_lab: GrowthLab | None = None,
) -> TransportReplay:
    lab = growth_lab if growth_lab is not None else GrowthLab()
    spec = task.spec()
    development = lab.develop(engine, seed_spec, cycles)
    phenotype = engine.compile(development.final_state, spec)
    if phenotype.n_nodes < spec.min_nodes:
        return TransportReplay(
            grid_size=task.grid_size(),
            nest_row=NEST_ROW_START,
            nest_col=NEST_COL_START,
            nest_size=NEST_SIZE,
            frames=(),
            fitness=float(phenotype.n_nodes - spec.min_nodes),
            n_nodes=phenotype.n_nodes,
            skipped_undersized=True,
        )

    frames = _record_frames(engine, task, phenotype, env_seed)
    fitness = frames[-1].total_reward if frames else 0.0
    return TransportReplay(
        grid_size=task.grid_size(),
        nest_row=NEST_ROW_START,
        nest_col=NEST_COL_START,
        nest_size=NEST_SIZE,
        frames=frames,
        fitness=fitness,
        n_nodes=phenotype.n_nodes,
        skipped_undersized=False,
    )


def _record_frames(
    engine: INdpEngine,
    task: TransportTask,
    phenotype: Phenotype,
    env_seed: int | None,
) -> tuple[TransportFrame, ...]:
    runtimes = tuple(engine.reset(phenotype) for _ in range(task.n_agents()))
    observations = task.reset(env_seed)
    frames = [_snapshot(task, step=0, reward=0.0, total_reward=0.0)]
    total_reward = 0.0
    step = 0
    done = False
    while not done:
        next_runtimes: list[PhenotypeRuntime] = []
        actions = []
        for agent_index, runtime in enumerate(runtimes):
            next_runtime, outputs = engine.act(runtime, observations[agent_index])
            next_runtimes.append(next_runtime)
            actions.append(task.decode(outputs))
        result = task.step(tuple(actions))
        step += 1
        total_reward += result.reward
        frames.append(
            _snapshot(task, step=step, reward=result.reward, total_reward=total_reward)
        )
        observations = result.observations
        runtimes = tuple(next_runtimes)
        done = result.terminated or result.truncated
    return tuple(frames)


def _snapshot(
    task: TransportTask,
    *,
    step: int,
    reward: float,
    total_reward: float,
) -> TransportFrame:
    return TransportFrame(
        step=step,
        agents=task.agent_positions(),
        food=task.food_positions(),
        delivered=task.food_delivered(),
        reward=reward,
        total_reward=total_reward,
    )
