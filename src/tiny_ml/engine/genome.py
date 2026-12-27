from __future__ import annotations

from dataclasses import dataclass

from tiny_ml.domain.ndp import Genome, SeedSpec, Theta


@dataclass(frozen=True)
class GenomeLayout:
    embedding_dim: int
    n_seed_nodes: int
    gnca_hidden_dim: int
    replicator_hidden_dim: int
    edge_weight_hidden_dim: int
    coevolve_initial_embeddings: bool = True

    @property
    def seed_embedding_size(self) -> int:
        if not self.coevolve_initial_embeddings:
            return 0
        return self.n_seed_nodes * self.embedding_dim

    @property
    def gnca_size(self) -> int:
        return mlp_parameter_count(
            (self.embedding_dim, self.gnca_hidden_dim, self.embedding_dim)
        )

    @property
    def replicator_size(self) -> int:
        return mlp_parameter_count(
            (self.embedding_dim, self.replicator_hidden_dim, 1)
        )

    @property
    def edge_weight_size(self) -> int:
        return mlp_parameter_count(
            (self.embedding_dim * 2, self.edge_weight_hidden_dim, 1)
        )

    @property
    def total_size(self) -> int:
        return (
            self.seed_embedding_size
            + self.gnca_size
            + self.replicator_size
            + self.edge_weight_size
        )


@dataclass(frozen=True)
class UnpackedGenome:
    seed_embeddings: tuple[tuple[float, ...], ...] | None
    gnca_theta: Theta
    replicator_theta: Theta
    edge_weight_theta: Theta


def mlp_parameter_count(layer_sizes: tuple[int, ...]) -> int:
    total = 0
    for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
        total += in_dim * out_dim + out_dim
    return total


def layout_for_seed(
    seed_spec: SeedSpec,
    gnca_hidden_dim: int,
    replicator_hidden_dim: int,
    edge_weight_hidden_dim: int,
    coevolve_initial_embeddings: bool = True,
) -> GenomeLayout:
    return GenomeLayout(
        embedding_dim=seed_spec.embedding_dim,
        n_seed_nodes=seed_spec.n_nodes,
        gnca_hidden_dim=gnca_hidden_dim,
        replicator_hidden_dim=replicator_hidden_dim,
        edge_weight_hidden_dim=edge_weight_hidden_dim,
        coevolve_initial_embeddings=coevolve_initial_embeddings,
    )


def require_genome(seed_spec: SeedSpec) -> Genome:
    if seed_spec.genome is None:
        raise ValueError("NdpEngine.seed requires seed_spec.genome")
    return seed_spec.genome


def layout_for_genome(
    genome: Genome,
    embedding_dim: int,
    gnca_hidden_dim: int,
    replicator_hidden_dim: int,
    edge_weight_hidden_dim: int,
    coevolve_initial_embeddings: bool = True,
) -> GenomeLayout:
    program_layout = GenomeLayout(
        embedding_dim=embedding_dim,
        n_seed_nodes=0,
        gnca_hidden_dim=gnca_hidden_dim,
        replicator_hidden_dim=replicator_hidden_dim,
        edge_weight_hidden_dim=edge_weight_hidden_dim,
        coevolve_initial_embeddings=False,
    )
    program_size = program_layout.total_size
    extra = len(genome.theta) - program_size
    if extra < 0:
        raise ValueError("genome is shorter than the NDP program parameters")
    if not coevolve_initial_embeddings:
        if extra != 0:
            raise ValueError("genome length does not match the NDP program layout")
        n_seed_nodes = 0
    else:
        if extra % embedding_dim != 0:
            raise ValueError("genome seed-embedding slice is not aligned")
        n_seed_nodes = extra // embedding_dim
    return GenomeLayout(
        embedding_dim=embedding_dim,
        n_seed_nodes=n_seed_nodes,
        gnca_hidden_dim=gnca_hidden_dim,
        replicator_hidden_dim=replicator_hidden_dim,
        edge_weight_hidden_dim=edge_weight_hidden_dim,
        coevolve_initial_embeddings=coevolve_initial_embeddings,
    )


def unpack_genome(genome: Genome, layout: GenomeLayout) -> UnpackedGenome:
    theta = genome.theta
    if len(theta) != layout.total_size:
        raise ValueError(
            f"genome length {len(theta)} does not match layout size {layout.total_size}"
        )

    offset = 0
    seed_embeddings: tuple[tuple[float, ...], ...] | None = None
    if layout.coevolve_initial_embeddings:
        values = theta[offset : offset + layout.seed_embedding_size]
        offset += layout.seed_embedding_size
        seed_embeddings = tuple(
            tuple(values[index : index + layout.embedding_dim])
            for index in range(0, layout.seed_embedding_size, layout.embedding_dim)
        )

    gnca_theta = theta[offset : offset + layout.gnca_size]
    offset += layout.gnca_size
    replicator_theta = theta[offset : offset + layout.replicator_size]
    offset += layout.replicator_size
    edge_weight_theta = theta[offset : offset + layout.edge_weight_size]
    return UnpackedGenome(
        seed_embeddings=seed_embeddings,
        gnca_theta=gnca_theta,
        replicator_theta=replicator_theta,
        edge_weight_theta=edge_weight_theta,
    )
