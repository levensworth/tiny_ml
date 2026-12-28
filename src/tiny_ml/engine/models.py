"""NDP MLPs: GNCA transform, replication, and edge-weight models.

Implement the shared node programs here. The simulation talks only to
`INdpEngine` and never imports this module.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tiny_ml.domain.ndp import NodeView, Theta


class SimpleMLP(nn.Module):
    def __init__(
        self,
        layer_sizes: tuple[int, ...],
        last_layer_activated: bool = False,
    ) -> None:
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output dims")
        self.layer_sizes = layer_sizes
        self.last_layer_activated = last_layer_activated
        layers: list[nn.Module] = []
        for index, (in_dim, out_dim) in enumerate(
            zip(layer_sizes[:-1], layer_sizes[1:], strict=True)
        ):
            layers.append(nn.Linear(in_dim, out_dim))
            if index < len(layer_sizes) - 2:
                layers.append(nn.Tanh())
        if last_layer_activated:
            layers.append(nn.Tanh())
        self.layers = nn.ModuleList(layers)

    @classmethod
    def from_weights(
        cls,
        layer_sizes: tuple[int, ...],
        flattened_weights: Theta,
        last_layer_activated: bool = False,
    ) -> SimpleMLP:
        mlp = cls(layer_sizes, last_layer_activated=last_layer_activated)
        mlp.load_theta(flattened_weights)
        return mlp

    def get_weights(self) -> Theta:
        values: list[float] = []
        for parameter in self.parameters():
            values.extend(parameter.detach().reshape(-1).tolist())
        return tuple(float(value) for value in values)

    def load_theta(self, theta: Theta) -> None:
        offset = 0
        for parameter in self.parameters():
            width = parameter.numel()
            chunk = theta[offset : offset + width]
            if len(chunk) != width:
                raise ValueError("theta is too short for this MLP")
            parameter.data.copy_(
                torch.tensor(chunk, dtype=parameter.dtype).view_as(parameter)
            )
            offset += width
        if offset != len(theta):
            raise ValueError("theta is too long for this MLP")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ReplicatorModel:
    def __init__(self, mlp: SimpleMLP) -> None:
        self.mlp = mlp

    def should_replicate(self, node: NodeView) -> bool:
        output = self.mlp(torch.tensor(node.embedding, dtype=torch.float32))
        return bool(output.reshape(-1)[0].item() > 0.0)

    def replication_score(self, node: NodeView) -> float:
        output = self.mlp(torch.tensor(node.embedding, dtype=torch.float32))
        return float(output.reshape(-1)[0].item())

    def update_model_weights(self, theta: Theta) -> None:
        self.mlp.load_theta(theta)


class EdgeWeightModel:
    def __init__(self, mlp: SimpleMLP) -> None:
        self.mlp = mlp

    def get_weight(self, src: NodeView, dst: NodeView) -> float:
        features = torch.tensor(src.embedding + dst.embedding, dtype=torch.float32)
        output = self.mlp(features)
        return float(output.reshape(-1)[0].item())

    def update_model_weights(self, theta: Theta) -> None:
        self.mlp.load_theta(theta)


class GNCAModel:
    def __init__(self, mlp: SimpleMLP) -> None:
        self.mlp = mlp

    def create_new_embeddings(self, node: NodeView) -> NodeView:
        update = self.mlp(torch.tensor(node.embedding, dtype=torch.float32))
        new_embedding = tuple(float(value) for value in update.reshape(-1).tolist())
        return NodeView(id=node.id, embedding=new_embedding)

    def update_model_weights(self, theta: Theta) -> None:
        self.mlp.load_theta(theta)
