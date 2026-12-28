"""Developmental cycles: message passing, replication, and weight updates.

Own the seed graph and `grow_step` here. Keep this module free of Gymnasium
and task scoring. The candidate genome arrives on `SeedSpec`; CMA-ES stays
outside this engine.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from tiny_ml.domain.interfaces import INdpEngine
from tiny_ml.domain.ndp import (
    DevelopmentalState,
    EdgeView,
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
from tiny_ml.engine.genome import (
    layout_for_genome,
    layout_for_seed,
    require_genome,
    unpack_genome,
)
from tiny_ml.engine.models import EdgeWeightModel, GNCAModel, ReplicatorModel, SimpleMLP


@dataclass(frozen=True)
class NdpPrograms:
    gnca: GNCAModel
    replicator: ReplicatorModel
    edge_weight: EdgeWeightModel


class NdpEngine(INdpEngine):
    def __init__(
        self,
        extra_thinking_time: int = 0,
        gnca_hidden_dim: int = 8,
        replicator_hidden_dim: int = 8,
        edge_weight_hidden_dim: int = 2,
    ) -> None:
        self._extra_thinking_time = extra_thinking_time
        self._gnca_hidden_dim = gnca_hidden_dim
        self._replicator_hidden_dim = replicator_hidden_dim
        self._edge_weight_hidden_dim = edge_weight_hidden_dim

    def seed(self, seed_spec: SeedSpec) -> DevelopmentalState:
        genome = require_genome(seed_spec)
        layout = layout_for_seed(
            seed_spec,
            gnca_hidden_dim=self._gnca_hidden_dim,
            replicator_hidden_dim=self._replicator_hidden_dim,
            edge_weight_hidden_dim=self._edge_weight_hidden_dim,
        )
        unpacked = unpack_genome(genome, layout)
        embeddings = _seed_embeddings(seed_spec, unpacked.seed_embeddings)
        edges = _complete_edges(seed_spec.n_nodes)
        snapshot = GraphSnapshot(
            cycle=0,
            nodes=tuple(
                NodeView(id=index, embedding=embeddings[index])
                for index in range(seed_spec.n_nodes)
            ),
            edges=edges,
            diameter=undirected_diameter(seed_spec.n_nodes, edges),
        )
        return DevelopmentalState(
            cycle=0,
            snapshot=snapshot,
            last_event=None,
            genome=genome,
        )

    def grow_step(self, state: DevelopmentalState) -> DevelopmentalState:
        programs = self._programs_from_genome(state)
        new_embeddings = self._apply_gnca_model(state, programs.gnca)
        updated_snapshot, replicated_node_ids, new_node_ids = self._apply_replicator_model(
            state.snapshot,
            new_embeddings,
            programs,
        )
        updated_snapshot = self._apply_edge_weight_model(
            updated_snapshot,
            programs.edge_weight,
        )
        return DevelopmentalState(
            cycle=state.cycle + 1,
            snapshot=updated_snapshot,
            last_event=GrowthEvent(
                replicated_node_ids=replicated_node_ids,
                new_node_ids=new_node_ids,
                pruned_edges=(),
            ),
            genome=state.genome,
        )

    def snapshot(self, state: DevelopmentalState) -> GraphSnapshot:
        return state.snapshot

    def compile(self, state: DevelopmentalState, task_spec: TaskSpec) -> Phenotype:
        snapshot = state.snapshot
        input_ids, output_ids = io_ids(snapshot.n_nodes, task_spec)
        return Phenotype(
            n_nodes=snapshot.n_nodes,
            weights=weight_matrix_from_edges(
                snapshot.n_nodes,
                snapshot.edges,
                directed=False,
            ),
            input_ids=input_ids,
            output_ids=output_ids,
            thinking_time=snapshot.diameter + self._extra_thinking_time,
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

    def _programs_from_genome(self, state: DevelopmentalState) -> NdpPrograms:
        embedding_dim = len(state.snapshot.nodes[0].embedding)
        layout = layout_for_genome(
            state.genome,
            embedding_dim=embedding_dim,
            gnca_hidden_dim=self._gnca_hidden_dim,
            replicator_hidden_dim=self._replicator_hidden_dim,
            edge_weight_hidden_dim=self._edge_weight_hidden_dim,
        )
        unpacked = unpack_genome(state.genome, layout)
        return NdpPrograms(
            gnca=GNCAModel(
                SimpleMLP.from_weights(
                    (embedding_dim, self._gnca_hidden_dim, embedding_dim),
                    unpacked.gnca_theta,
                    last_layer_activated=True,
                )
            ),
            replicator=ReplicatorModel(
                SimpleMLP.from_weights(
                    (embedding_dim, self._replicator_hidden_dim, 1),
                    unpacked.replicator_theta,
                )
            ),
            edge_weight=EdgeWeightModel(
                SimpleMLP.from_weights(
                    (embedding_dim * 2, self._edge_weight_hidden_dim, 1),
                    unpacked.edge_weight_theta,
                    last_layer_activated=True,
                )
            ),
        )

    def _apply_edge_weight_model(
        self,
        snapshot: GraphSnapshot,
        edge_weight_model: EdgeWeightModel,
    ) -> GraphSnapshot:
        if snapshot.n_nodes < 2:
            return snapshot

        nodes = {node.id: node for node in snapshot.nodes}
        pairwise_weights: dict[tuple[int, int], float] = {}
        edges: list[EdgeView] = []
        for edge in snapshot.edges:
            pair = (edge.src, edge.dst) if edge.src <= edge.dst else (edge.dst, edge.src)
            if pair not in pairwise_weights:
                pairwise_weights[pair] = edge_weight_model.get_weight(
                    nodes[pair[0]],
                    nodes[pair[1]],
                )
            edges.append(
                EdgeView(
                    src=edge.src,
                    dst=edge.dst,
                    weight=pairwise_weights[pair],
                )
            )
        updated_edges = tuple(edges)
        return GraphSnapshot(
            cycle=snapshot.cycle,
            nodes=snapshot.nodes,
            edges=updated_edges,
            diameter=undirected_diameter(snapshot.n_nodes, updated_edges),
        )

    def _apply_replicator_model(
        self,
        snapshot: GraphSnapshot,
        new_embeddings: dict[int, tuple[float, ...]],
        programs: NdpPrograms,
    ) -> tuple[GraphSnapshot, tuple[int, ...], tuple[int, ...]]:
        nodes = list(snapshot.nodes)
        edges = list(snapshot.edges)
        replicated_node_ids: list[int] = []
        new_node_ids: list[int] = []
        next_id = max((node.id for node in nodes), default=-1) + 1
        parents = tuple(snapshot.nodes)

        for node in parents:
            updated_parent = NodeView(id=node.id, embedding=new_embeddings[node.id])
            if programs.replicator.replication_score(updated_parent) <= 0.0:
                continue
            neighbors = _neighbor_ids(snapshot, node.id)
            parent_ids = (node.id,) + neighbors
            child_embedding = _mean_embedding(
                tuple(new_embeddings[parent_id] for parent_id in parent_ids)
            )
            child = NodeView(id=next_id, embedding=child_embedding)
            nodes.append(child)
            for parent_id in parent_ids:
                edges.append(EdgeView(src=parent_id, dst=child.id, weight=1.0))
            replicated_node_ids.append(node.id)
            new_node_ids.append(child.id)
            next_id += 1

        updated_nodes = tuple(
            NodeView(id=node.id, embedding=new_embeddings.get(node.id, node.embedding))
            for node in nodes
        )
        updated_edges = tuple(edges)
        return (
            GraphSnapshot(
                cycle=snapshot.cycle + 1,
                nodes=updated_nodes,
                edges=updated_edges,
                diameter=undirected_diameter(len(updated_nodes), updated_edges),
            ),
            tuple(replicated_node_ids),
            tuple(new_node_ids),
        )

    def _apply_gnca_model(
        self,
        state: DevelopmentalState,
        gnca_model: GNCAModel,
    ) -> dict[int, tuple[float, ...]]:
        snapshot = state.snapshot
        thinking_time = snapshot.diameter + self._extra_thinking_time
        embeddings = {node.id: node.embedding for node in snapshot.nodes}

        for _ in range(thinking_time):
            pooled = _weighted_pool(snapshot, embeddings)
            next_embeddings: dict[int, tuple[float, ...]] = {}
            for node_id, embedding in pooled.items():
                updated = gnca_model.create_new_embeddings(
                    NodeView(id=node_id, embedding=embedding)
                )
                next_embeddings[node_id] = updated.embedding
            embeddings = next_embeddings
        return embeddings


def _seed_embeddings(
    seed_spec: SeedSpec,
    genome_embeddings: tuple[tuple[float, ...], ...] | None,
) -> tuple[tuple[float, ...], ...]:
    if seed_spec.initial_embeddings is not None:
        if len(seed_spec.initial_embeddings) != seed_spec.n_nodes:
            raise ValueError("initial_embeddings length must match n_nodes")
        return seed_spec.initial_embeddings
    if genome_embeddings is not None:
        if len(genome_embeddings) != seed_spec.n_nodes:
            raise ValueError("genome seed embeddings must match n_nodes")
        return genome_embeddings
    return tuple(
        tuple(1.0 for _ in range(seed_spec.embedding_dim))
        for _ in range(seed_spec.n_nodes)
    )


def _complete_edges(n_nodes: int) -> tuple[EdgeView, ...]:
    edges: list[EdgeView] = []
    for src in range(n_nodes):
        for dst in range(src, n_nodes):
            edges.append(EdgeView(src=src, dst=dst, weight=1.0))
    return tuple(edges)


def _weighted_pool(
    snapshot: GraphSnapshot,
    embeddings: dict[int, tuple[float, ...]],
) -> dict[int, tuple[float, ...]]:
    weights = weight_matrix_from_edges(
        snapshot.n_nodes,
        snapshot.edges,
        directed=False,
    )
    id_to_index = {node.id: index for index, node in enumerate(snapshot.nodes)}
    pooled: dict[int, tuple[float, ...]] = {}
    width = len(next(iter(embeddings.values())))
    for node in snapshot.nodes:
        index = id_to_index[node.id]
        incoming = weights[index]
        if all(weight == 0.0 for weight in incoming):
            pooled[node.id] = embeddings[node.id]
            continue
        accumulated = [0.0] * width
        for source in snapshot.nodes:
            weight = weights[id_to_index[source.id]][index]
            if weight == 0.0:
                continue
            source_embedding = embeddings[source.id]
            for dim in range(width):
                accumulated[dim] += weight * source_embedding[dim]
        pooled[node.id] = tuple(accumulated)
    return pooled


def _neighbor_ids(snapshot: GraphSnapshot, node_id: int) -> tuple[int, ...]:
    neighbors: list[int] = []
    for edge in snapshot.edges:
        if edge.src == node_id and edge.dst != node_id:
            neighbors.append(edge.dst)
        elif edge.dst == node_id and edge.src != node_id:
            neighbors.append(edge.src)
    return tuple(neighbors)


def _mean_embedding(embeddings: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
    if not embeddings:
        raise ValueError("cannot average an empty embedding set")
    width = len(embeddings[0])
    return tuple(
        sum(embedding[index] for embedding in embeddings) / len(embeddings)
        for index in range(width)
    )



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