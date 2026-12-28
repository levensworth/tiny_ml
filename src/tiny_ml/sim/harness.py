from __future__ import annotations

from tiny_ml.domain.interfaces import ICollectiveTask, INdpEngine, ITask
from tiny_ml.domain.ndp import (
    Action,
    EpisodeTrace,
    EvaluationReport,
    Observation,
    Outputs,
    Phenotype,
    PhenotypeRuntime,
    QueryTrace,
    SeedSpec,
    TaskKind,
)
from tiny_ml.sim.growth_lab import GrowthLab
from tiny_ml.sim.tasks.xor import XOR_TARGETS, XorTask


class TaskHarness:
    def __init__(self, growth_lab: GrowthLab | None = None) -> None:
        self._growth_lab = growth_lab if growth_lab is not None else GrowthLab()

    def evaluate(
        self,
        engine: INdpEngine,
        task: ITask | ICollectiveTask,
        seed_spec: SeedSpec,
        cycles: int,
        env_seed: int | None = None,
        n_episodes: int = 1,
    ) -> EvaluationReport:
        if n_episodes < 1:
            raise ValueError("n_episodes must be >= 1")

        spec = task.spec()
        development = self._growth_lab.develop(engine, seed_spec, cycles)
        phenotype = engine.compile(development.final_state, spec)
        final_snapshot = development.snapshots[-1]

        if phenotype.n_nodes < spec.min_nodes:
            return EvaluationReport(
                task_name=spec.name,
                fitness=float(phenotype.n_nodes - spec.min_nodes),
                growth_snapshots=development.snapshots,
                query_traces=(),
                episode_traces=(),
                n_nodes=final_snapshot.n_nodes,
                n_edges=final_snapshot.n_edges,
                skipped_undersized=True,
            )

        if spec.kind is TaskKind.QUERY:
            if not isinstance(task, ITask):
                raise TypeError("query tasks require ITask")
            query_traces = self._run_queries(engine, task, phenotype, env_seed)
            fitness = float(sum(trace.reward for trace in query_traces))
            return EvaluationReport(
                task_name=spec.name,
                fitness=fitness,
                growth_snapshots=development.snapshots,
                query_traces=query_traces,
                episode_traces=(),
                n_nodes=final_snapshot.n_nodes,
                n_edges=final_snapshot.n_edges,
                skipped_undersized=False,
            )

        if spec.kind is TaskKind.COLLECTIVE:
            if not isinstance(task, ICollectiveTask):
                raise TypeError("collective tasks require ICollectiveTask")
            episode_traces = tuple(
                self._run_collective_episode(
                    engine,
                    task,
                    phenotype,
                    _episode_seed(env_seed, index),
                )
                for index in range(n_episodes)
            )
            fitness = sum(trace.total_reward for trace in episode_traces) / n_episodes
            return EvaluationReport(
                task_name=spec.name,
                fitness=fitness,
                growth_snapshots=development.snapshots,
                query_traces=(),
                episode_traces=episode_traces,
                n_nodes=final_snapshot.n_nodes,
                n_edges=final_snapshot.n_edges,
                skipped_undersized=False,
            )

        if not isinstance(task, ITask):
            raise TypeError("episode tasks require ITask")
        episode_traces = tuple(
            self._run_episode(engine, task, phenotype, _episode_seed(env_seed, index))
            for index in range(n_episodes)
        )
        fitness = sum(trace.total_reward for trace in episode_traces) / n_episodes
        return EvaluationReport(
            task_name=spec.name,
            fitness=fitness,
            growth_snapshots=development.snapshots,
            query_traces=(),
            episode_traces=episode_traces,
            n_nodes=final_snapshot.n_nodes,
            n_edges=final_snapshot.n_edges,
            skipped_undersized=False,
        )

    def _run_queries(
        self,
        engine: INdpEngine,
        task: ITask,
        phenotype: Phenotype,
        env_seed: int | None,
    ) -> tuple[QueryTrace, ...]:
        runtime = engine.reset(phenotype)
        observation = task.reset(env_seed)
        traces: list[QueryTrace] = []
        query_index = 0
        done = False
        while not done:
            runtime, outputs = engine.act(runtime, observation)
            action = task.decode(outputs)
            result = task.step(action)
            expected = _query_expected(task, query_index)
            traces.append(
                QueryTrace(
                    observation=observation,
                    activations=runtime.activations,
                    outputs=outputs,
                    action=action,
                    expected=expected,
                    reward=result.reward,
                )
            )
            observation = result.observation
            done = result.terminated or result.truncated
            query_index += 1
        return tuple(traces)

    def _run_episode(
        self,
        engine: INdpEngine,
        task: ITask,
        phenotype: Phenotype,
        env_seed: int | None,
    ) -> EpisodeTrace:
        runtime = engine.reset(phenotype)
        observation = task.reset(env_seed)
        observations: list[Observation] = []
        activations: list[tuple[float, ...]] = []
        outputs_over_time: list[tuple[float, ...]] = []
        actions: list[int | tuple[float, ...]] = []
        rewards: list[float] = []
        done = False
        while not done:
            runtime, outputs = engine.act(runtime, observation)
            action = task.decode(outputs)
            result = task.step(action)
            observations.append(observation)
            activations.append(runtime.activations)
            outputs_over_time.append(outputs)
            actions.append(action)
            rewards.append(result.reward)
            observation = result.observation
            done = result.terminated or result.truncated
        return EpisodeTrace(
            observations=tuple(observations),
            activations=tuple(activations),
            outputs=tuple(outputs_over_time),
            actions=tuple(actions),
            rewards=tuple(rewards),
            total_reward=float(sum(rewards)),
        )

    def _run_collective_episode(
        self,
        engine: INdpEngine,
        task: ICollectiveTask,
        phenotype: Phenotype,
        env_seed: int | None,
    ) -> EpisodeTrace:
        runtimes = tuple(engine.reset(phenotype) for _ in range(task.n_agents()))
        observations_batch = task.reset(env_seed)
        observations_trace: list[Observation] = []
        activations: list[tuple[float, ...]] = []
        outputs_over_time: list[Outputs] = []
        actions: list[Action] = []
        rewards: list[float] = []
        done = False
        while not done:
            next_runtimes: list[PhenotypeRuntime] = []
            step_actions: list[Action] = []
            step_outputs: list[Outputs] = []
            step_activations: list[tuple[float, ...]] = []
            for agent_index, runtime in enumerate(runtimes):
                observation = observations_batch[agent_index]
                next_runtime, outputs = engine.act(runtime, observation)
                action = task.decode(outputs)
                next_runtimes.append(next_runtime)
                step_actions.append(action)
                step_outputs.append(outputs)
                step_activations.append(next_runtime.activations)
            result = task.step(tuple(step_actions))
            observations_trace.append(_flatten_observations(observations_batch))
            activations.append(_flatten_activations(step_activations))
            outputs_over_time.append(_flatten_outputs(step_outputs))
            actions.append(_flatten_actions(step_actions))
            rewards.append(result.reward)
            observations_batch = result.observations
            runtimes = tuple(next_runtimes)
            done = result.terminated or result.truncated
        return EpisodeTrace(
            observations=tuple(observations_trace),
            activations=tuple(activations),
            outputs=tuple(outputs_over_time),
            actions=tuple(actions),
            rewards=tuple(rewards),
            total_reward=float(sum(rewards)),
        )


def _flatten_observations(batch: tuple[Observation, ...]) -> Observation:
    return tuple(value for observation in batch for value in observation)


def _flatten_activations(batch: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
    return tuple(value for activations in batch for value in activations)


def _flatten_outputs(batch: tuple[Outputs, ...]) -> Outputs:
    return tuple(value for outputs in batch for value in outputs)


def _flatten_actions(batch: tuple[Action, ...]) -> Action:
    flat: list[float] = []
    for action in batch:
        if isinstance(action, int):
            flat.append(float(action))
        else:
            flat.extend(float(bit) for bit in action)
    return tuple(flat)


def _episode_seed(env_seed: int | None, index: int) -> int | None:
    if env_seed is None:
        return None
    return env_seed + index


def _query_expected(task: ITask, query_index: int) -> int:
    if isinstance(task, XorTask):
        return task.expected_at(query_index)
    if 0 <= query_index < len(XOR_TARGETS):
        return XOR_TARGETS[query_index]
    raise TypeError("query tasks must expose expected labels")
