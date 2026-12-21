"""RouteGraph-Mona: route signatures, class route anchors and the online confusion graph.

The wrapped backbone contains routed Mona adapters (``MonaAdapter(routed=True)``).
After a forward pass every adapter holds its per-sample routing weights over the
3x3 / 5x5 / 7x7 kernels.  From them we build, for each image,

* the **route signature** ``r = normalize([mean_l w_l, std_l w_l])`` (6-d), where
  ``l`` runs over all Mona adapters of the network;
* its cosine similarity to ``K`` learnable **route anchors** per class.

The anchor and confusion-graph losses (``rgmona.losses``) act on these
similarities only during training.  At inference the wrapper is a plain
classifier: ``model(x)`` returns logits.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mona import MonaAdapter

ROUTE_SIGNATURE_DIM = 6  # mean and std over adapters of 3 routing weights


@dataclass
class RouteOutput:
    route_logits: torch.Tensor  # (B, C) scaled, target-margin-adjusted anchor cosine
    class_sim: torch.Tensor  # (B, C) max-over-anchors cosine similarity
    route_features: torch.Tensor  # (B, 6) normalised route signature
    confusion_graph: Optional[torch.Tensor]  # (C, C) row-normalised, or None


class RouteGraphMona(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        num_anchors: int = 1,
        route_scale: float = 30.0,
        route_margin: float = 0.05,
        graph_momentum: float = 0.95,
        graph_update: str = "online",
    ):
        super().__init__()
        if num_classes <= 1:
            raise ValueError("RouteGraph-Mona needs at least two classes.")
        if graph_update not in {"online", "uniform", "random"}:
            raise ValueError(f"Unknown graph_update {graph_update!r}.")
        self.model = model
        self.route_scale = float(route_scale)
        self.route_margin = float(route_margin)
        self.graph_momentum = float(graph_momentum)
        self.graph_update = graph_update

        # Attribute names (route_centers, confusion_graph) are kept from the
        # research code so that state dicts stay compatible.
        self.route_centers = nn.Parameter(torch.empty(num_classes, max(1, int(num_anchors)), ROUTE_SIGNATURE_DIM))
        nn.init.xavier_uniform_(self.route_centers.flatten(0, 1))

        if graph_update == "random":
            graph = torch.rand(num_classes, num_classes)
        else:
            graph = torch.ones(num_classes, num_classes)
        graph.fill_diagonal_(0.0)
        graph = graph / graph.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("confusion_graph", graph)

    def _route_weights(self):
        return [
            module.last_route_weights
            for module in self.model.modules()
            if isinstance(module, MonaAdapter) and module.last_route_weights is not None
        ]

    def route_signature(self) -> torch.Tensor:
        weights = self._route_weights()
        if not weights:
            raise RuntimeError("No routed Mona adapter produced routing weights; run a forward pass first.")
        stack = torch.stack(weights, dim=0)  # (L, B, 3)
        mean = stack.mean(dim=0)
        std = stack.std(dim=0, unbiased=False) if stack.shape[0] > 1 else torch.zeros_like(mean)
        return F.normalize(torch.cat([mean, std], dim=-1), dim=-1)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None, return_route: bool = False):
        logits = self.model(x)
        if not return_route:
            return logits

        features = self.route_signature()
        anchors = F.normalize(self.route_centers, dim=-1)
        sim = torch.einsum("bd,ckd->bck", features, anchors)
        class_sim = sim.max(dim=-1).values
        route_logits = class_sim.clamp(-1.0, 1.0)
        if labels is not None and self.route_margin > 0:
            one_hot = F.one_hot(labels, num_classes=route_logits.shape[1]).to(route_logits)
            route_logits = route_logits - one_hot * self.route_margin
        return logits, RouteOutput(
            route_logits=route_logits * self.route_scale,
            class_sim=class_sim,
            route_features=features,
            confusion_graph=self.confusion_graph.detach(),
        )

    @torch.no_grad()
    def update_confusion_graph(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """EMA update of G[y, j] with the softmax mass the model puts on wrong class j.

        Called once per training step, before the losses are computed.  With
        ``graph_update`` = "uniform" or "random" the graph stays fixed (Tab. 5).
        """
        if self.graph_update != "online":
            return
        num_classes = self.confusion_graph.shape[0]
        probs = F.softmax(logits.detach(), dim=-1).clone()
        probs.scatter_(1, labels[:, None], 0.0)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)

        batch_graph = torch.zeros_like(self.confusion_graph)
        batch_graph.index_add_(0, labels, probs.to(batch_graph.dtype))
        counts = torch.bincount(labels, minlength=num_classes).to(batch_graph.device)
        rows = counts > 0
        if not rows.any():
            return
        batch_graph[rows] = batch_graph[rows] / counts[rows, None].to(batch_graph.dtype).clamp_min(1.0)
        momentum = min(max(self.graph_momentum, 0.0), 0.999)
        self.confusion_graph[rows] = momentum * self.confusion_graph[rows] + (1.0 - momentum) * batch_graph[rows]
        self.confusion_graph.fill_diagonal_(0.0)
        self.confusion_graph[:] = self.confusion_graph / self.confusion_graph.sum(dim=1, keepdim=True).clamp_min(1e-8)
