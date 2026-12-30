from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ActionKind(Enum):
    DISCRETE = "discrete"
    CONTINUOUS = "continuous"


class NodeRole(Enum):
    INPUT = "input"
    HIDDEN = "hidden"
    OUTPUT = "output"


class TaskKind(Enum):
    QUERY = "query"
    EPISODE = "episode"
    COLLECTIVE = "collective"


type Observation = tuple[float, ...]
type Outputs = tuple[float, ...]
type Action = int | tuple[float, ...]
type Embedding = tuple[float, ...]
type WeightMatrix = tuple[tuple[float, ...], ...]
type Theta = tuple[float, ...]


@dataclass(frozen=True)
class Genome:
    theta: Theta


@dataclass(frozen=True)
class TaskSpec:
    name: str
    observation_dim: int
    action_dim: int
    action_kind: ActionKind
    min_nodes: int
    kind: TaskKind


@dataclass(frozen=True)
class SeedSpec:
    n_nodes: int
    embedding_dim: int
    initial_embeddings: tuple[Embedding, ...] | None = None
    directed: bool = False
    genome: Genome | None = None


@dataclass(frozen=True)
class NodeView:
    id: int
    embedding: Embedding


@dataclass(frozen=True)
class EdgeView:
    src: int
    dst: int
    weight: float


@dataclass(frozen=True)
class GraphSnapshot:
    cycle: int
    nodes: tuple[NodeView, ...]
    edges: tuple[EdgeView, ...]
    diameter: int

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)


@dataclass(frozen=True)
class GrowthEvent:
    replicated_node_ids: tuple[int, ...]
    new_node_ids: tuple[int, ...]
    pruned_edges: tuple[EdgeView, ...]


@dataclass(frozen=True)
class DevelopmentalState:
    cycle: int
    snapshot: GraphSnapshot
    last_event: GrowthEvent | None
    genome: Genome


@dataclass(frozen=True)
class Phenotype:
    n_nodes: int
    weights: WeightMatrix
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    thinking_time: int
    directed: bool = False


@dataclass(frozen=True)
class PhenotypeRuntime:
    phenotype: Phenotype
    activations: tuple[float, ...]


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class CollectiveStepResult:
    observations: tuple[Observation, ...]
    reward: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class QueryTrace:
    observation: Observation
    activations: tuple[float, ...]
    outputs: Outputs
    action: Action
    expected: int
    reward: float


@dataclass(frozen=True)
class EpisodeTrace:
    observations: tuple[Observation, ...]
    activations: tuple[tuple[float, ...], ...]
    outputs: tuple[Outputs, ...]
    actions: tuple[Action, ...]
    rewards: tuple[float, ...]
    total_reward: float


@dataclass(frozen=True)
class EvaluationReport:
    task_name: str
    fitness: float
    growth_snapshots: tuple[GraphSnapshot, ...]
    query_traces: tuple[QueryTrace, ...]
    episode_traces: tuple[EpisodeTrace, ...]
    n_nodes: int
    n_edges: int
    skipped_undersized: bool


@dataclass(frozen=True)
class DevelopmentTrace:
    snapshots: tuple[GraphSnapshot, ...]
    events: tuple[GrowthEvent | None, ...]
    final_state: DevelopmentalState


def assign_node_roles(n_nodes: int, spec: TaskSpec) -> tuple[NodeRole, ...]:
    roles: list[NodeRole] = []
    output_start = max(n_nodes - spec.action_dim, 0)
    for node_id in range(n_nodes):
        if node_id >= output_start:
            roles.append(NodeRole.OUTPUT)
        elif node_id < spec.observation_dim:
            roles.append(NodeRole.INPUT)
        else:
            roles.append(NodeRole.HIDDEN)
    return tuple(roles)


def io_ids(n_nodes: int, spec: TaskSpec) -> tuple[tuple[int, ...], tuple[int, ...]]:
    input_ids = tuple(range(min(spec.observation_dim, n_nodes)))
    output_start = max(n_nodes - spec.action_dim, 0)
    output_ids = tuple(range(output_start, n_nodes))
    return input_ids, output_ids


def undirected_diameter(n_nodes: int, edges: tuple[EdgeView, ...]) -> int:
    if n_nodes <= 1:
        return 0

    neighbors: list[set[int]] = [set() for _ in range(n_nodes)]
    for edge in edges:
        if edge.src == edge.dst:
            continue
        if 0 <= edge.src < n_nodes and 0 <= edge.dst < n_nodes:
            neighbors[edge.src].add(edge.dst)
            neighbors[edge.dst].add(edge.src)

    diameter = 0
    for start in range(n_nodes):
        seen = {start}
        frontier = [start]
        distance = 0
        while frontier:
            distance += 1
            nxt: list[int] = []
            for node in frontier:
                for neighbor in neighbors[node]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        nxt.append(neighbor)
            frontier = nxt
            if frontier:
                diameter = max(diameter, distance)
        if len(seen) < n_nodes:
            return int(n_nodes**0.5)
    return diameter


def weight_matrix_from_edges(
    n_nodes: int,
    edges: tuple[EdgeView, ...],
    directed: bool,
) -> WeightMatrix:
    matrix = [[0.0 for _ in range(n_nodes)] for _ in range(n_nodes)]
    for edge in edges:
        matrix[edge.src][edge.dst] = edge.weight
        if not directed:
            matrix[edge.dst][edge.src] = edge.weight
    return tuple(tuple(row) for row in matrix)
