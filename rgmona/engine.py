import sys

import torch.nn as nn
from tqdm import tqdm

from .losses import routegraph_loss
from .models.routegraph import RouteGraphMona


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch: int,
    grad_clip_norm: float = 1.0,
    route_lambda: float = 0.03,
    route_margin: float = 0.05,
    use_anchor_loss: bool = True,
    use_graph_loss: bool = True,
):
    model.train()
    is_routegraph = isinstance(model, RouteGraphMona)
    running_loss = running_ce = running_aux = 0.0
    aux_samples = 0
    correct = 0

    progress = tqdm(loader, desc=f"Epoch {epoch}", unit="batch", disable=not sys.stderr.isatty())
    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if is_routegraph:
            logits, route = model(images, labels=labels, return_route=True)
            # Update G with this batch's (detached) predictions before using it.
            model.update_confusion_graph(logits, labels)
        else:
            logits, route = model(images), None

        loss, loss_ce, loss_aux = routegraph_loss(
            logits,
            route,
            labels,
            criterion,
            route_lambda=route_lambda if is_routegraph else 0.0,
            route_margin=route_margin,
            use_anchor_loss=use_anchor_loss,
            use_graph_loss=use_graph_loss,
        )
        loss.backward()
        if grad_clip_norm and grad_clip_norm > 0:
            nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), max_norm=grad_clip_norm)
        optimizer.step()

        batch = images.size(0)
        running_loss += loss.item() * batch
        running_ce += loss_ce.item() * batch
        if loss_aux is not None:
            running_aux += loss_aux.item() * batch
            aux_samples += batch
        correct += (logits.argmax(1) == labels).sum().item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    size = len(loader.dataset)
    return {
        "loss": running_loss / size,
        "ce_loss": running_ce / size,
        "aux_loss": running_aux / aux_samples if aux_samples else None,
        "acc": correct / size,
    }
