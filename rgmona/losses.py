"""RouteGraph-Mona training losses.

Total loss (paper, Eq. for L):

    L = CE(logits, y) + lambda_m * (L_anchor + L_graph)

* ``L_anchor`` = mean of (a) cross-entropy on the scaled route-anchor logits
  (with the target margin already applied by the model) and (b) a hinge that
  keeps the target anchor at least ``margin`` above the closest other anchor.
* ``L_graph`` = confusion-weighted route margin: for each wrong class j the
  hinge ``[margin + s_j - s_y]_+`` is weighted by the confusion-graph row
  ``G[y, j]`` (renormalised without the diagonal).
"""

import torch
import torch.nn.functional as F

from .models.routegraph import RouteOutput


def route_anchor_loss(route: RouteOutput, labels: torch.Tensor, criterion, margin: float) -> torch.Tensor:
    losses = [criterion(route.route_logits, labels)]
    if margin > 0:
        class_sim = route.class_sim
        pos = class_sim.gather(1, labels[:, None]).squeeze(1)
        neg = class_sim.masked_fill(F.one_hot(labels, class_sim.shape[1]).bool(), -torch.inf).max(dim=1).values
        losses.append(F.relu(float(margin) + neg - pos).mean())
    return torch.stack(losses).mean()


def route_graph_loss(route: RouteOutput, labels: torch.Tensor, margin: float):
    graph = route.confusion_graph
    if graph is None or graph.numel() == 0:
        return None
    class_sim = route.class_sim
    num_classes = class_sim.shape[1]
    pos = class_sim.gather(1, labels[:, None]).squeeze(1)
    pair_weights = graph.to(class_sim.device, dtype=class_sim.dtype)[labels].clone()
    pair_weights.scatter_(1, labels[:, None], 0.0)
    pair_weights = pair_weights / pair_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    pair_mask = (~F.one_hot(labels, num_classes=num_classes).bool()).to(dtype=class_sim.dtype)
    pair_margin = F.relu(float(margin) + class_sim - pos[:, None]) * pair_mask
    return (pair_weights * pair_margin).sum(dim=1).mean()


def routegraph_loss(
    logits: torch.Tensor,
    route: RouteOutput,
    labels: torch.Tensor,
    criterion,
    route_lambda: float,
    route_margin: float,
    use_anchor_loss: bool = True,
    use_graph_loss: bool = True,
):
    """Returns (total, ce, aux) where ``aux`` is None if no auxiliary term is active."""
    loss_ce = criterion(logits, labels)
    aux_terms = []
    if route_lambda > 0 and route is not None:
        if use_anchor_loss:
            aux_terms.append(float(route_lambda) * route_anchor_loss(route, labels, criterion, route_margin))
        if use_graph_loss:
            graph_term = route_graph_loss(route, labels, route_margin)
            if graph_term is not None:
                aux_terms.append(float(route_lambda) * graph_term)
    if not aux_terms:
        return loss_ce, loss_ce.detach(), None
    loss_aux = torch.stack(aux_terms).sum()
    return loss_ce + loss_aux, loss_ce.detach(), loss_aux.detach()
