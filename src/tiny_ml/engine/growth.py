"""Developmental cycles: message passing, replication, and weight updates.

Own the seed graph and `grow_step` here. Keep this module free of Gymnasium
and task scoring.
"""





from re import A
from tiny_ml.domain import DevelopmentalState, EdgeView, GraphSnapshot, GrowthEvent, NodeView, SeedSpec
from tiny_ml.domain.interfaces import INdpEngine
from tiny_ml.domain.ndp import undirected_diameter
from tiny_ml.engine.models import EdgeWeightModel, GNCAModel, ReplicatorModel, SimpleMLP
from tiny_ml.engine.trainer import CMAES


class NdpEngine(INdpEngine):

    GNCA_HIDDEN_DIM = 8 
    REPLICATOR_HIDDEN_DIM = 8
    EDGE_WEIGHT_HIDDEN_DIM = 2

    def __init__(self, epochs: int, generations: int, trainer: CMAES, seed_spec: SeedSpec, extra_thinking_time: int = 0 ) -> None:
        self._trainer = trainer
        self._extra_thinking_time = extra_thinking_time
        
        self._development_epochs = epochs
        self._development_generations = generations
        self._num_agents = 50
        
        # initialize the models
        
        self._state = self.seed(seed_spec)

        self._node_id_counter = seed_spec.n_nodes

        

    def seed(self, seed_spec: SeedSpec) -> DevelopmentalState:
        # generate the initial graph for this seed spec
        self._theta = self._trainer.draw_new_agent()
        initial_embedding_theta = self._theta[0:seed_spec.n_nodes]
        gnca_theta = self._theta[seed_spec.n_nodes+1: self._]
        replicator_theta = self._theta[seed_spec.n_nodes:seed_spec.n_nodes]
        edge_weight_theta = self._theta[seed_spec.n_nodes]

        self._gnca_model = GNCAModel(SimpleMLP.from_weights((seed_spec.embedding_dim, self.GNCA_HIDDEN_DIM, seed_spec.embedding_dim), gnca_theta))
        self._replicator_model = ReplicatorModel(SimpleMLP.from_weights((seed_spec.n_nodes, self.REPLICATOR_HIDDEN_DIM, 1), replicator_theta))
        self._edge_weight_model = EdgeWeightModel(SimpleMLP.from_weights((seed_spec.embedding_dim * 2, self.EDGE_WEIGHT_HIDDEN_DIM, 1), edge_weight_theta))

        seed_spec.initial_embeddings = initial_embedding_theta
        embeddings = _seed_embeddings(seed_spec)
        edges = _complete_edges(seed_spec.n_nodes)


        return DevelopmentalState(
            cycle=0,
            snapshot=GraphSnapshot(
                cycle=0,
                nodes=tuple(NodeView(id=i, embedding=embeddings[i]) for i in range(seed_spec.n_nodes)),
                edges=edges,
                diameter=undirected_diameter(seed_spec.n_nodes, edges),
                phenotype_theta=tuple(1.0 for _ in range(seed_spec.n_nodes))
            ),
            last_event=None,
            phenotype_theta=tuple(1.0 for _ in range(seed_spec.n_nodes))
        )



    def grow_step(self, state: DevelopmentalState) -> DevelopmentalState:
        # apply gnca model to the embeddings by doing graph convolution
        # apply replicator model to check for possible nodes which need to tbe exploded
        # apply edge weight model to update the edge weights

        # reutrn new state
        old_counter = self._node_id_counter
        new_embeddings = self._apply_gnca_model(state)
        updated_snapshot, replicated_node_ids = self._apply_replicator_model(state.snapshot, new_embeddings)
        updated_snapshot = self._apply_edge_weight_model(updated_snapshot)
        return DevelopmentalState(
            cycle=state.cycle + 1,
            snapshot=updated_snapshot,
            last_event=GrowthEvent(
                replicated_node_ids=tuple(replicated_node_ids), 
                new_node_ids=tuple(range(old_counter, self._node_id_counter)), 
                pruned_edges=())
            ,
            phenotype_theta=state.phenotype_theta
        )


    def _apply_edge_weight_model(self, snapshot: GraphSnapshot) -> GraphSnapshot:
        for edge in snapshot.edges:
            edge.weight = self._edge_weight_model.get_weight(edge.src, edge.dst)
        return snapshot

    def _apply_replicator_model(self, snapshot: GraphSnapshot, new_embeddings: dict[NodeView, tuple[float, ...]]) -> tuple[GraphSnapshot, list[int]]:
        replicated_node_ids: list[int] = []
        for node in snapshot.nodes:
            if self._replicator_model.should_replicate(node):
                new_node = NodeView(id=self._node_id_counter, embedding=new_embeddings[node])
                replicated_node_ids.append(new_node.id)
                snapshot.nodes = snapshot.nodes + (new_node,)
                new_mean_weight = sum(self._edge_weight_model.get_weight(node, neighbour) for neighbour in new_embeddings.keys()) / len(new_embeddings.keys())
                snapshot.edges = snapshot.edges + (EdgeView(src=node.id, dst=new_node.id, weight=new_mean_weight),)
                self._node_id_counter += 1
        return snapshot, replicated_node_ids

    def _apply_gnca_model(self, state: DevelopmentalState) -> dict[NodeView, tuple[float, ...]]:
        graph_diamenter = undirected_diameter(len(state.snapshot.nodes), state.snapshot.edges)

        
        new_embeddings: dict[NodeView, tuple[float, ...]] = {}
        
        for node in state.snapshot.nodes:
            neighbours: set[NodeView] = set()
            for _ in range(graph_diamenter):
                for neighbour in neighbours:
                    neighbours.update(self._get_neighbours(state, neighbour.id))

            mean_neighbour_embedding = tuple(sum(neighbour.embedding) / len(neighbours) for neighbour in neighbours)
            new_embeddings[node] = self._gnca_model.create_new_embeddings(mean_neighbour_embedding).embedding
                
        return new_embeddings
        

    def _get_neighbours(self, state: DevelopmentalState, node_id: int) -> set[NodeView]:
        neighbours: set[NodeView] = set()
        for edge in state.snapshot.edges:
            if edge.src == node_id:
                neighbours.add(state.snapshot.nodes[edge.dst])
            elif edge.dst == node_id:
                neighbours.add(state.snapshot.nodes[edge.src])
        return neighbours
                    
                    


    def snapshot(self, state: DevelopmentalState) -> GraphSnapshot:
        embeddings = tuple(node.embedding for node in state.snapshot.nodes)
        edges = tuple(EdgeView(src=edge.src, dst=edge.dst, weight=self._edge_weight_model(edge.src, edge.dst)) for edge in state.snapshot.edges)
        return GraphSnapshot(
            cycle=state.cycle,
            nodes=tuple(NodeView(id=i, embedding=embeddings[i]) for i in range(len(embeddings))),
            edges=edges,
            diameter=undirected_diameter(len(embeddings), edges),
            phenotype_theta=self._theta
        )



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
