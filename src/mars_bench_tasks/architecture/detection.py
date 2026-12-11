"""Mars-Bench's head boxing an image's objects: Faster R-CNN."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import torch
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor, nn
from torch.nn import functional
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.convnext import LayerNorm2d
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.image_list import ImageList

from mars_bench_tasks.architecture.components.grid import token_grid
from shared.dataset.models import DetectionTarget

PYRAMID_CHANNELS = 256

Detections = list[dict[str, np.ndarray]]


def mean_average_precision(
    predictions: Sequence[dict[str, np.ndarray]], targets: Sequence[DetectionTarget]
) -> float:
    """Return COCO's mean average precision as Mars-Bench scores it.

    Args:
        predictions: Each image's boxes in pixels, scores and categories from 1.
        targets: Each image's objects.

    Returns:
        map: torchmetrics' mAP over IoU thresholds 0.5 to 0.95.
    """
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.update(
        [
            {key: torch.as_tensor(one) for key, one in held.items()}
            for held in predictions
        ],
        [
            {
                "boxes": torch.as_tensor(target.boxes),
                "labels": torch.as_tensor(target.labels),
            }
            for target in targets
        ],
    )
    return float(metric.compute()["map"])


class FasterRCNNHead(nn.Module):
    """Mars-Bench's Faster R-CNN over ViTDet's simple pyramid of the tokens.

    The pyramid builds four levels from the one grid of tokens (Li et al. 2022);
    the proposal and box heads are torchvision's Faster R-CNN defaults.

    Attributes:
        metric: What its predictions are scored by.
        scales: From the grid to strides 4, 8, 16 and 32 in pixels.
        outputs: From each level to the pyramid's channels.
        out_channels: The pyramid's channels, as torchvision's detector reads them.
        rpn: torchvision's region proposal network.
        roi_heads: torchvision's box heads.
        patch: The side of one patch in pixels.
        patch_m: The ground side of one patch, in metres.
    """

    metric = "mAP"
    score = staticmethod(mean_average_precision)

    def __init__(self, dim: int, classes: int, patch: int, patch_m: float) -> None:
        """Build the head for one token width.

        Args:
            dim: The token width.
            classes: How many object categories there are, background left out.
            patch: The side of one patch in pixels.
            patch_m: The ground side of one patch, in metres.
        """
        super().__init__()
        self.scales = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(dim, dim // 2, 2, 2),
                    LayerNorm2d(dim // 2),
                    nn.GELU(),
                    nn.ConvTranspose2d(dim // 2, dim // 4, 2, 2),
                ),
                nn.ConvTranspose2d(dim, dim // 2, 2, 2),
                nn.Identity(),
                nn.MaxPool2d(2),
            ]
        )
        self.outputs = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, PYRAMID_CHANNELS, 1, bias=False),
                LayerNorm2d(PYRAMID_CHANNELS),
                nn.Conv2d(PYRAMID_CHANNELS, PYRAMID_CHANNELS, 3, padding=1, bias=False),
                LayerNorm2d(PYRAMID_CHANNELS),
            )
            for width in (dim // 4, dim // 2, dim, dim)
        )
        self.out_channels = PYRAMID_CHANNELS
        detector = FasterRCNN(self, num_classes=classes + 1)
        self.rpn, self.roi_heads = detector.rpn, detector.roi_heads
        self.patch, self.patch_m = patch, patch_m

    def forward(self, context: Context) -> tuple[OrderedDict[str, Tensor], ImageList]:
        """Return the pyramid of the tokens, and the images' sides it stands for.

        Args:
            context: Every image's tokens, without their CLS.

        Returns:
            features: Each level of the pyramid, then its max-pooled top, as
                torchvision's feature pyramid names them.
            images: An empty batch as wide as the grid in pixels, each image's own
                side beside it.
        """
        grid, sides = token_grid(context, self.patch_m)  # (B, D, h, w), (B, 2)
        levels = [
            output(scale(grid))
            for scale, output in zip(self.scales, self.outputs, strict=True)
        ]
        features = OrderedDict((str(at), one) for at, one in enumerate(levels))
        features["pool"] = functional.max_pool2d(levels[-1], 1, 2)
        height, width = grid.shape[-2:]
        images = ImageList(
            grid.new_zeros(len(grid), 0, height * self.patch, width * self.patch),
            [
                (int(rows) * self.patch, int(columns) * self.patch)
                for rows, columns in sides
            ],
        )
        return features, images

    def loss(
        self,
        output: tuple[OrderedDict[str, Tensor], ImageList],
        targets: list[dict[str, Tensor]],
    ) -> Tensor:
        """Return Faster R-CNN's four losses summed.

        Args:
            output: The pyramid and the images' sides.
            targets: Each image's boxes in pixels and categories from 1.

        Returns:
            loss: The proposals' and the boxes' classification and regression. ()
        """
        features, images = output
        # torchvision's detectors compute their losses in training mode alone
        self.rpn.train(), self.roi_heads.train()
        proposals, proposal_losses = self.rpn(images, features, targets)
        _, box_losses = self.roi_heads(features, proposals, images.image_sizes, targets)
        self.rpn.train(self.training), self.roi_heads.train(self.training)
        return sum((proposal_losses | box_losses).values())

    def predict(self, output: tuple[OrderedDict[str, Tensor], ImageList]) -> Detections:
        """Return each image's boxes, as torchvision's detector keeps them.

        Args:
            output: The pyramid and the images' sides.

        Returns:
            detections: Each image's boxes in pixels, scores and categories from 1.
        """
        features, images = output
        self.rpn.eval(), self.roi_heads.eval()
        proposals, _ = self.rpn(images, features)
        detections, _ = self.roi_heads(features, proposals, images.image_sizes)
        self.rpn.train(self.training), self.roi_heads.train(self.training)
        return [
            {
                "boxes": one["boxes"].float().cpu().numpy(),
                "scores": one["scores"].float().cpu().numpy(),
                "labels": one["labels"].cpu().numpy(),
            }
            for one in detections
        ]
