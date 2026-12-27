"""NDP MLPs: GNCA transform, replication, and edge-weight models.

Implement the shared node programs here. The simulation talks only to
`INdpEngine` and never imports this module.
"""


import torch.nn as nn
import torch

from tiny_ml.domain import NodeView



class ReplicatorModel:
    """Representation of the model which decides whether to replicate a node.

    This model is responsible for deciding whether to replicate a node based on its embedding.
    It is a simple MLP that takes in the embedding of the node and outputs a probability of replication.
    The probability is then used to decide whether to replicate the node.
    """
    def __init__(self, mlp: "SimpleMLP") -> None:
        self.mlp = _SimpleMLP(n_nodes, embedding_dim)
        self.mlp.update(embedding_theta)

    def should_replicate(self, node: NodeView) -> bool:
        return self.mlp(torch.tensor(node.embedding)) > 0.5


    def update_model_weights(self, theta: tuple[float, ...]) -> None:
        self.mlp.update(theta)

class EdgeWeightModel:
    """Representation of the model which decides the weight of an edge between two nodes.

    This model is responsible for deciding the weight of an edge between two nodes based on their embeddings.
    It is a simple MLP that takes in the embeddings of the two nodes and outputs a weight.
    The weight is then used to determine the weight of the edge between the two nodes.
    """
    def __init__(self, mlp: "SimpleMLP") -> None:
        self.mlp = mlp

    def get_weight(self, src: NodeView, dst: NodeView) -> float:
        return self.mlp(torch.tensor([src.embedding, dst.embedding]))

    def update_model_weights(self, theta: tuple[float, ...]) -> None:
        self.mlp.update(theta)


class GNCAModel:
    """Representation of the model which updates the node embedding based on the neighbouring activations 
    in a graph convolution.
    """

    def __init__(self, mlp: "SimpleMLP") -> None:
        self.mlp = mlp

    def create_new_embeddings(self, node: NodeView) -> NodeView:
        update = self.mlp(torch.tensor(node.embedding))
        new_embedding = tuple(node.embedding[i] + update[i] for i in range(len(node.embedding)))
        return NodeView(
            id=node.id,
            embedding=new_embedding
        )

    def update_model_weights(self, theta: tuple[float, ...]) -> None:
        self.mlp.update(theta)

        
    

class SimpleMLP(nn.Module):
    def __init__(self, layer_sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.layer_sizes = layer_sizes
        self.layers = [nn.Tanh() for i in range(len(layer_sizes)-2)] + [nn.Linear(layer_sizes[-2], layer_sizes[-1])]

    @classmethod
    def from_weights(cls, layer_sizes: tuple[int, ...], flattened_weights: tuple[float, ...]) -> "SimpleMLP":
        mlp = cls(layer_sizes)
        mlp._set_weights(layer_sizes, flattened_weights)
        return mlp

    def get_weights(self) -> tuple[float, ...]:
        return tuple(layer.weight.data.flatten() for layer in self.layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def _set_weights(self, layers_sizes: tuple[int, ...], flattened_weights: tuple[float, ...]) -> None:
        for i in range(len(layers_sizes)-1):
            self.layers[i].weight.data = flattened_weights[i*layers_sizes[i]:(i+1)*layers_sizes[i+1]]



