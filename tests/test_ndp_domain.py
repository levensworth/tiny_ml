from __future__ import annotations

from tiny_ml.domain.ndp import (
    ActionKind,
    EdgeView,
    Genome,
    NodeRole,
    SeedSpec,
    TaskKind,
    TaskSpec,
    assign_node_roles,
    io_ids,
    undirected_diameter,
    weight_matrix_from_edges,
)


XOR_SPEC = TaskSpec(
    name="xor",
    observation_dim=2,
    action_dim=2,
    action_kind=ActionKind.DISCRETE,
    min_nodes=4,
    kind=TaskKind.QUERY,
)


def test_seed_spec_defaults_to_undirected_graph() -> None:
    spec = SeedSpec(n_nodes=1, embedding_dim=1)
    assert spec.directed is False
    assert spec.initial_embeddings is None
    assert spec.genome is None


def test_seed_spec_can_carry_the_initial_genome() -> None:
    genome = Genome(theta=(0.1, -0.2, 0.3))
    spec = SeedSpec(n_nodes=1, embedding_dim=1, genome=genome)
    assert spec.genome == genome
    assert spec.genome.theta == (0.1, -0.2, 0.3)


def test_io_ids_use_first_inputs_and_last_outputs() -> None:
    input_ids, output_ids = io_ids(5, XOR_SPEC)
    assert input_ids == (0, 1)
    assert output_ids == (3, 4)


def test_assign_node_roles_marks_hidden_nodes_between_io() -> None:
    roles = assign_node_roles(5, XOR_SPEC)
    assert roles == (
        NodeRole.INPUT,
        NodeRole.INPUT,
        NodeRole.HIDDEN,
        NodeRole.OUTPUT,
        NodeRole.OUTPUT,
    )


def test_undirected_diameter_of_a_path_and_a_single_node() -> None:
    assert undirected_diameter(1, ()) == 0
    edges = (
        EdgeView(src=0, dst=1, weight=1.0),
        EdgeView(src=1, dst=2, weight=1.0),
    )
    assert undirected_diameter(3, edges) == 2


def test_undirected_diameter_falls_back_when_graph_is_disconnected() -> None:
    assert undirected_diameter(4, ()) == 2


def test_weight_matrix_from_undirected_edges_is_symmetric() -> None:
    edges = (EdgeView(src=0, dst=1, weight=0.5),)
    matrix = weight_matrix_from_edges(2, edges, directed=False)
    assert matrix == ((0.0, 0.5), (0.5, 0.0))
