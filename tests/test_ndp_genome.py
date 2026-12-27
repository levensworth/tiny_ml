from __future__ import annotations

from tiny_ml.domain.ndp import Genome, SeedSpec
from tiny_ml.engine.genome import layout_for_seed, unpack_genome
from tiny_ml.engine.growth import NdpEngine


def _zero_genome(seed_spec: SeedSpec) -> Genome:
    engine = NdpEngine()
    layout = layout_for_seed(
        seed_spec,
        gnca_hidden_dim=engine._gnca_hidden_dim,
        replicator_hidden_dim=engine._replicator_hidden_dim,
        edge_weight_hidden_dim=engine._edge_weight_hidden_dim,
    )
    return Genome(theta=tuple(0.0 for _ in range(layout.total_size)))


def test_unpack_genome_splits_seed_embeddings_and_program_slices() -> None:
    seed_spec = SeedSpec(n_nodes=1, embedding_dim=1)
    layout = layout_for_seed(
        seed_spec,
        gnca_hidden_dim=8,
        replicator_hidden_dim=8,
        edge_weight_hidden_dim=2,
    )
    theta = tuple(float(index) for index in range(layout.total_size))
    unpacked = unpack_genome(Genome(theta=theta), layout)
    assert unpacked.seed_embeddings == ((0.0,),)
    assert unpacked.gnca_theta == theta[1 : 1 + layout.gnca_size]
    assert unpacked.replicator_theta == theta[
        1 + layout.gnca_size : 1 + layout.gnca_size + layout.replicator_size
    ]


def test_ndp_engine_seed_keeps_the_genome_on_developmental_state() -> None:
    seed_spec = SeedSpec(n_nodes=1, embedding_dim=1)
    genome = _zero_genome(seed_spec)
    state = NdpEngine().seed(
        SeedSpec(n_nodes=1, embedding_dim=1, genome=genome)
    )
    assert state.genome == genome
    assert state.snapshot.n_nodes == 1
    assert state.snapshot.nodes[0].embedding == (0.0,)


def test_ndp_engine_seed_requires_a_genome() -> None:
    try:
        NdpEngine().seed(SeedSpec(n_nodes=1, embedding_dim=1))
    except ValueError as exc:
        assert "genome" in str(exc)
    else:
        raise AssertionError("expected seed to require a genome")
