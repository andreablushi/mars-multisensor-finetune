"""What the heads are trained to lower: MOMO's for segmentation, DETR's for boxes."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional
from torchvision.ops import box_convert, box_iou, generalized_box_iou

from mars_bench_ctx.configs.schema import MatchingConfig, SegmentationLossConfig
from mars_bench_ctx.dataset.loader import IGNORED

UNMATCHED = -100


def boundary_loss(logits: Tensor, target: Tensor, boundary_weight: float) -> Tensor:
    """Return MOMO's boundary loss: each pixel's cross-entropy, raised on a class edge.

    Args:
        logits: Every pixel's class scores. (B, C, H, W)
        target: Every pixel's class, IGNORED where none is scored. (B, H, W)
        boundary_weight: How much more an edge pixel weighs.

    Returns:
        loss: The mean over pixels, an ignored one counted as zero. ()
    """
    kernel = logits.new_ones(1, 1, 3, 3)
    edge = torch.zeros_like(logits[:, 0])
    for one in range(logits.shape[1]):
        held = (target == one).to(logits.dtype).unsqueeze(1)
        inside = (functional.conv2d(held, kernel, padding=1) == 9).to(logits.dtype)
        edge = edge + (held - inside).squeeze(1)
    error = functional.cross_entropy(
        logits, target, reduction="none", ignore_index=IGNORED
    )
    return (error * (1 + boundary_weight * edge)).mean()


def segmentation_loss(
    logits: Tensor,
    target: Tensor,
    weights: Tensor | None,
    segmentation_config: SegmentationLossConfig,
) -> Tensor:
    """Return MOMO's segmentation loss: Dice, class-weighted cross-entropy and boundary.

    Args:
        logits: Every pixel's class scores. (B, C, H, W)
        target: Every pixel's class, IGNORED where none is scored. (B, H, W)
        weights: Each class's weight in the cross-entropy, or None for even. (C,)
        segmentation_config: The weight of each term.

    Returns:
        loss: The weighted sum of the terms. ()
    """
    logits = logits.float()
    dice = smp.losses.DiceLoss("multiclass", from_logits=True, ignore_index=IGNORED)
    entropy = functional.cross_entropy(
        logits, target, weight=weights, ignore_index=IGNORED
    )
    return (
        segmentation_config.dice * dice(logits, target)
        + segmentation_config.cross_entropy * entropy
        + segmentation_config.boundary
        * boundary_loss(logits, target, segmentation_config.boundary_weight)
    )


def matched_box_loss(
    logits: Tensor,
    boxes: Tensor,
    targets: list[dict[str, Tensor]],
    side: int,
    matching_config: MatchingConfig,
) -> Tensor:
    """Return DETR's loss, each object matched to one query (Carion et al. 2020).

    A query left unmatched that lands on a crowd box is not scored as no object.

    Args:
        logits: Each query's category scores, no object last. (B, Q, K + 1)
        boxes: Each query's box centre and size over the image's side. (B, Q, 4)
        targets: Each image's boxes in pixels, categories from 1 and crowd flags.
        side: The image's side in pixels.
        matching_config: The no-object weight and each term's weight.

    Returns:
        loss: The classification term over every query, the L1 and generalised IoU
            terms over the matched boxes, each over the objects. ()
    """
    no_object = logits.shape[-1] - 1
    probabilities = logits.softmax(-1)
    wanted = torch.full(logits.shape[:2], no_object, device=logits.device)
    predicted, true = [], []
    for at, target in enumerate(targets):
        crowd = target["iscrowd"].bool()
        held = box_convert(target["boxes"][~crowd] / side, "xyxy", "cxcywh")
        classes = target["labels"][~crowd] - 1
        corners = box_convert(boxes[at], "cxcywh", "xyxy")
        if len(held):
            cost = (
                matching_config.l1 * torch.cdist(boxes[at], held, p=1)
                - matching_config.label * probabilities[at][:, classes]
                - matching_config.giou
                * generalized_box_iou(corners, box_convert(held, "cxcywh", "xyxy"))
            )
            rows, columns = (
                torch.as_tensor(one, device=logits.device)
                for one in linear_sum_assignment(cost.detach().cpu().numpy())
            )
            wanted[at, rows] = classes[columns]
            predicted.append(boxes[at][rows])
            true.append(held[columns])
        if crowd.any():
            near = box_iou(corners, target["boxes"][crowd] / side).amax(1) > 0.5
            wanted[at, (wanted[at] == no_object) & near] = UNMATCHED
    weight = logits.new_ones(no_object + 1)
    weight[-1] = matching_config.no_object
    classification = functional.cross_entropy(
        logits.flatten(0, 1), wanted.flatten(), weight=weight, ignore_index=UNMATCHED
    )
    count = max(sum(len(one) for one in true), 1)
    if not true:
        return matching_config.label * classification + 0 * boxes.sum()
    predicted, true = torch.cat(predicted), torch.cat(true)
    overlap = generalized_box_iou(
        box_convert(predicted, "cxcywh", "xyxy"), box_convert(true, "cxcywh", "xyxy")
    ).diag()
    return (
        matching_config.label * classification
        + matching_config.l1
        * functional.l1_loss(predicted, true, reduction="sum")
        / count
        + matching_config.giou * (1 - overlap).sum() / count
    )
