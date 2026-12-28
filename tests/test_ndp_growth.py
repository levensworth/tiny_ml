from __future__ import annotations

import numpy as np
import torch

from tiny_ml.domain.ndp import EdgeView, Genome, GraphSnapshot, NodeView, SeedSpec
from tiny_ml.engine.genome import layout_for_seed
from tiny_ml.engine.growth import NdpEngine, _weighted_pool
from tiny_ml.engine.models import ReplicatorModel, SimpleMLP
from tiny_ml.sim.harness import TaskHarness
from tiny_ml.sim.tasks.xor import XorTask


def _engine_genome(engine: NdpEngine, embedding_dim: int, fill: float) -> Genome:
    layout = layout_for_seed(
        SeedSpec(n_nodes=1, embedding_dim=embedding_dim),
        gnca_hidden_dim=engine._gnca_hidden_dim,
        replicator_hidden_dim=engine._replicator_hidden_dim,
        edge_weight_hidden_dim=engine._edge_weight_hidden_dim,
    )
    return Genome(theta=tuple(fill for _ in range(layout.total_size)))


def test_seed_graph_includes_the_dense_self_link() -> None:
    engine = NdpEngine()
    genome = _engine_genome(engine, embedding_dim=1, fill=0.1)
    state = engine.seed(SeedSpec(n_nodes=1, embedding_dim=1, genome=genome))
    assert state.snapshot.edges == (EdgeView(src=0, dst=0, weight=1.0),)


def test_seed_growth_skips_thinking_when_diameter_is_zero() -> None:
    engine = NdpEngine()
    genome = _engine_genome(engine, embedding_dim=1, fill=0.7)
    state = engine.seed(SeedSpec(n_nodes=1, embedding_dim=1, genome=genome))
    programs = engine._programs_from_genome(state)
    seed_embedding = state.snapshot.nodes[0].embedding

    updated = engine._apply_gnca_model(state, programs.gnca)

    assert state.snapshot.diameter == 0
    assert updated[0] == seed_embedding


def test_gnca_and_weight_models_bound_outputs_with_tanh() -> None:
    engine = NdpEngine()
    genome = _engine_genome(engine, embedding_dim=1, fill=3.0)
    state = engine.seed(SeedSpec(n_nodes=1, embedding_dim=1, genome=genome))
    programs = engine._programs_from_genome(state)

    embedding = programs.gnca.create_new_embeddings(
        NodeView(id=0, embedding=(8.0,))
    ).embedding
    weight = programs.edge_weight.get_weight(
        NodeView(id=0, embedding=(8.0,)),
        NodeView(id=1, embedding=(-8.0,)),
    )
    replicator_score = programs.replicator.replication_score(
        NodeView(id=0, embedding=(8.0,))
    )

    assert all(-1.0 <= value <= 1.0 for value in embedding)
    assert -1.0 <= weight <= 1.0
    assert abs(replicator_score) > 1.0


def test_weighted_pool_separates_equal_embeddings_when_degrees_differ() -> None:
    snapshot = GraphSnapshot(
        cycle=1,
        nodes=(
            NodeView(id=0, embedding=(1.0,)),
            NodeView(id=1, embedding=(1.0,)),
        ),
        edges=(
            EdgeView(src=0, dst=0, weight=1.0),
            EdgeView(src=0, dst=1, weight=1.0),
        ),
        diameter=1,
    )
    pooled = _weighted_pool(snapshot, {0: (1.0,), 1: (1.0,)})
    assert pooled[0] == (2.0,)
    assert pooled[1] == (1.0,)


def test_weighted_pool_uses_edge_weights_and_is_not_a_plain_mean() -> None:
    snapshot = GraphSnapshot(
        cycle=0,
        nodes=(
            NodeView(id=0, embedding=(1.0,)),
            NodeView(id=1, embedding=(0.0,)),
        ),
        edges=(EdgeView(src=0, dst=1, weight=0.5),),
        diameter=1,
    )
    pooled = _weighted_pool(
        snapshot,
        {0: (1.0,), 1: (0.0,)},
    )
    assert pooled[0] == (0.0,)
    assert pooled[1] == (0.5,)


def test_replicator_grows_only_when_score_is_positive() -> None:
    mlp = SimpleMLP((1, 1))
    with torch.no_grad():
        mlp.layers[0].weight.fill_(1.0)
        mlp.layers[0].bias.fill_(0.0)
    replicator = ReplicatorModel(mlp)
    assert replicator.replication_score(NodeView(id=0, embedding=(0.2,))) > 0.0
    assert replicator.should_replicate(NodeView(id=0, embedding=(0.2,))) is True
    assert replicator.should_replicate(NodeView(id=1, embedding=(-0.2,))) is False
    assert replicator.should_replicate(NodeView(id=2, embedding=(0.0,))) is False


def test_weight_model_assigns_one_pairwise_weight_per_undirected_edge() -> None:
    engine = NdpEngine()
    layout = layout_for_seed(
        SeedSpec(n_nodes=1, embedding_dim=1),
        gnca_hidden_dim=engine._gnca_hidden_dim,
        replicator_hidden_dim=engine._replicator_hidden_dim,
        edge_weight_hidden_dim=engine._edge_weight_hidden_dim,
    )
    genome = Genome(theta=tuple(0.1 for _ in range(layout.total_size)))
    state = engine.seed(SeedSpec(n_nodes=1, embedding_dim=1, genome=genome))
    programs = engine._programs_from_genome(state)
    snapshot = GraphSnapshot(
        cycle=1,
        nodes=(
            NodeView(id=0, embedding=(0.2,)),
            NodeView(id=1, embedding=(0.8,)),
        ),
        edges=(
            EdgeView(src=0, dst=1, weight=1.0),
            EdgeView(src=1, dst=0, weight=1.0),
        ),
        diameter=1,
    )
    updated = engine._apply_edge_weight_model(snapshot, programs.edge_weight)
    weights = {(edge.src, edge.dst): edge.weight for edge in updated.edges}
    assert weights[(0, 1)] == weights[(1, 0)]
    assert weights[(0, 1)] != 1.0


def test_xor_outputs_can_differ_after_seed_self_link_growth() -> None:
    engine = NdpEngine()
    harness = TaskHarness()
    task = XorTask()
    layout = layout_for_seed(
        SeedSpec(n_nodes=1, embedding_dim=4),
        gnca_hidden_dim=engine._gnca_hidden_dim,
        replicator_hidden_dim=engine._replicator_hidden_dim,
        edge_weight_hidden_dim=engine._edge_weight_hidden_dim,
    )
    rng = np.random.default_rng(0)
    spreads: list[float] = []
    fitnesses: list[float] = []
    for _ in range(400):
        theta = tuple(float(value) for value in rng.normal(0.0, 1.0, size=layout.total_size))
        report = harness.evaluate(
            engine,
            task,
            SeedSpec(n_nodes=1, embedding_dim=4, genome=Genome(theta=theta)),
            cycles=4,
            env_seed=0,
        )
        fitnesses.append(report.fitness)
        if report.query_traces:
            spreads.append(
                max(abs(trace.outputs[0] - trace.outputs[1]) for trace in report.query_traces)
            )
    assert spreads
    assert max(spreads) > 1e-9
    assert max(fitnesses) > 2.0
