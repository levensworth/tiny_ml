"""Fixed-growth engine used only to prove the sim contract.

This is not the paper NDP. It adds one fully connected node per cycle and
runs a trivial scalar propagation so the lab and harness can be tested.
"""

from __future__ import annotations

import math

from tiny_ml.domain.interfaces import INdpEngine
from tiny_ml.domain.ndp import (
    DevelopmentalState,
    EdgeView,
    Genome,
    GraphSnapshot,
    GrowthEvent,
    NodeView,
    Observation,
    Outputs,
    Phenotype,
    PhenotypeRuntime,
    SeedSpec,
    TaskSpec,
    io_ids,
    undirected_diameter,
    weight_matrix_from_edges,
)

_DUMMY_GENOME = Genome(theta=())


def _seed_embeddings(seed_spec: SeedSpec) -> tuple[tuple[float, ...], ...]:
    if seed_spec.initial_embeddings is not None:
        if len(seed_spec.initial_embeddings) != seed_spec.n_nodes:
            raise ValueError("initial_embeddings length must match n_nodes")
        return seed_spec.initial_embeddings
    return tuple(
        tuple(1.0 for _ in range(seed_spec.embedding_dim))
        for _ in range(seed_spec.n_nodes)
    )


def _complete_edges(n_nodes: int) -> tuple[EdgeView, ...]:
    edges: list[EdgeView] = []
    for src in range(n_nodes):
        for dst in range(src + 1, n_nodes):
            edges.append(EdgeView(src=src, dst=dst, weight=1.0))
    return tuple(edges)


def _snapshot(
    cycle: int,
    embeddings: tuple[tuple[float, ...], ...],
    edges: tuple[EdgeView, ...],
) -> GraphSnapshot:
    nodes = tuple(
        NodeView(id=node_id, embedding=embedding)
        for node_id, embedding in enumerate(embeddings)
    )
    return GraphSnapshot(
        cycle=cycle,
        nodes=nodes,
        edges=edges,
        diameter=undirected_diameter(len(nodes), edges),
    )


class DummyNdpEngine(INdpEngine):
    def __init__(self, grow: bool = True, extra_thinking_time: int = 0) -> None:
        self._grow = grow
        self._extra_thinking_time = extra_thinking_time

    def seed(self, seed_spec: SeedSpec) -> DevelopmentalState:
        embeddings = _seed_embeddings(seed_spec)
        edges = _complete_edges(seed_spec.n_nodes)
        snapshot = _snapshot(cycle=0, embeddings=embeddings, edges=edges)
        genome = seed_spec.genome if seed_spec.genome is not None else _DUMMY_GENOME
        return DevelopmentalState(
            cycle=0,
            snapshot=snapshot,
            last_event=None,
            genome=genome,
        )

    def grow_step(self, state: DevelopmentalState) -> DevelopmentalState:
        snapshot = state.snapshot
        embeddings = tuple(node.embedding for node in snapshot.nodes)
        if not self._grow:
            next_snapshot = _snapshot(
                cycle=state.cycle + 1,
                embeddings=embeddings,
                edges=snapshot.edges,
            )
            event = GrowthEvent(
                replicated_node_ids=(),
                new_node_ids=(),
                pruned_edges=(),
            )
            return DevelopmentalState(
                cycle=state.cycle + 1,
                snapshot=next_snapshot,
                last_event=event,
                genome=state.genome,
            )

        parent_id = snapshot.n_nodes - 1
        child_id = snapshot.n_nodes
        child_embedding = embeddings[parent_id]
        next_embeddings = embeddings + (child_embedding,)
        next_edges = _complete_edges(len(next_embeddings))
        next_snapshot = _snapshot(
            cycle=state.cycle + 1,
            embeddings=next_embeddings,
            edges=next_edges,
        )
        event = GrowthEvent(
            replicated_node_ids=(parent_id,),
            new_node_ids=(child_id,),
            pruned_edges=(),
        )
        return DevelopmentalState(
            cycle=state.cycle + 1,
            snapshot=next_snapshot,
            last_event=event,
            genome=state.genome,
        )

    def snapshot(self, state: DevelopmentalState) -> GraphSnapshot:
        return state.snapshot

    def compile(self, state: DevelopmentalState, task_spec: TaskSpec) -> Phenotype:
        snapshot = state.snapshot
        input_ids, output_ids = io_ids(snapshot.n_nodes, task_spec)
        thinking_time = snapshot.diameter + self._extra_thinking_time
        return Phenotype(
            n_nodes=snapshot.n_nodes,
            weights=weight_matrix_from_edges(
                snapshot.n_nodes,
                snapshot.edges,
                directed=False,
            ),
            input_ids=input_ids,
            output_ids=output_ids,
            thinking_time=thinking_time,
            directed=False,
        )

    def reset(self, phenotype: Phenotype) -> PhenotypeRuntime:
        return PhenotypeRuntime(
            phenotype=phenotype,
            activations=tuple(0.0 for _ in range(phenotype.n_nodes)),
        )

    def act(
        self,
        runtime: PhenotypeRuntime,
        observation: Observation,
    ) -> tuple[PhenotypeRuntime, Outputs]:
        phenotype = runtime.phenotype
        if len(observation) != len(phenotype.input_ids):
            raise ValueError(
                "observation length must match the phenotype input node count"
            )

        activations = list(runtime.activations)
        for input_id, value in zip(phenotype.input_ids, observation, strict=True):
            activations[input_id] = value

        steps = max(phenotype.thinking_time, 1)
        for _ in range(steps):
            activations = _propagate(activations, phenotype.weights)
            for input_id, value in zip(phenotype.input_ids, observation, strict=True):
                activations[input_id] = value

        next_runtime = PhenotypeRuntime(
            phenotype=phenotype,
            activations=tuple(activations),
        )
        outputs = tuple(activations[node_id] for node_id in phenotype.output_ids)
        return next_runtime, outputs


def _propagate(
    activations: list[float],
    weights: tuple[tuple[float, ...], ...],
) -> list[float]:
    n_nodes = len(activations)
    updated: list[float] = []
    for dst in range(n_nodes):
        total = 0.0
        for src in range(n_nodes):
            total += weights[src][dst] * activations[src]
        updated.append(math.tanh(total))
    return updated
