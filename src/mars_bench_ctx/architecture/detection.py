"""The heads boxing an image's objects: Mars-Bench's Faster R-CNN, and the attentive."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from mars_multisensor_mae.architecture.models.context import Context
from torch import Tensor, nn
from torch.nn import functional
from torchvision.models.convnext import LayerNorm2d
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_convert

from mars_bench_ctx.architecture.components.grid import token_grid
from mars_bench_ctx.configs.schema import MatchingConfig
from mars_bench_ctx.finetuning.loss import matched_box_loss
from shared.architecture.components.attentive_probe import AttentiveProbe

PYRAMID_CHANNELS = 256

Detections = list[dict[str, np.ndarray]]


class FasterRCNNHead(nn.Module):
    """Mars-Bench's Faster R-CNN over ViTDet's simple pyramid of the tokens.

    The pyramid builds four levels from the one grid of tokens (Li et al. 2022);
    the proposal and box heads are torchvision's Faster R-CNN defaults.

    Attributes:
        scales: From the grid to strides 4, 8, 16 and 32 in pixels.
        outputs: From each level to the pyramid's channels.
        out_channels: The pyramid's channels, as torchvision's detector reads them.
        rpn: torchvision's region proposal network.
        roi_heads: torchvision's box heads.
        patch: The side of one patch in pixels.
        patch_m: The ground side of one patch, in metres.
    """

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
        """Return Faster R-CNN's four losses summed, crowd boxes left out.

        Args:
            output: The pyramid and the images' sides.
            targets: Each image's boxes in pixels, categories from 1 and crowd flags.

        Returns:
            loss: The proposals' and the boxes' classification and regression. ()
        """
        features, images = output
        held = [
            {key: one[key][one["iscrowd"] == 0] for key in ("boxes", "labels")}
            for one in targets
        ]
        # torchvision's detectors compute their losses in training mode alone
        self.rpn.train(), self.roi_heads.train()
        proposals, proposal_losses = self.rpn(images, features, held)
        _, box_losses = self.roi_heads(features, proposals, images.image_sizes, held)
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
            {key: one.float().cpu().numpy() for key, one in held.items()}
            for held in detections
        ]


class AttentiveDetectionHead(nn.Module):
    """The attentive head asking from a grid of anchor points, one object each.

    Each query is DETR's (Carion et al. 2020), placed at its anchor as Anchor DETR
    does (Wang et al. 2022): its box centre is an offset from the anchor.

    Attributes:
        attentive: The probe whose points sit on a grid over the image.
        anchors: Each point over the image's side, from its north-west corner. (Q, 2)
        classes: How many object categories there are.
        side: The image's side in pixels.
        matching_config: DETR's loss weights.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        depth: int,
        classes: int,
        matching_config: MatchingConfig,
        queries_side: int,
        side: int,
        pixel_m: float,
    ) -> None:
        """Build the head for one token width and side of image.

        Args:
            dim: The token width.
            heads: How many attention heads each block runs.
            depth: How many cross-attention blocks are stacked.
            classes: How many object categories there are.
            matching_config: DETR's loss weights.
            queries_side: How many queries stand along each side of an image.
            side: The image's side in pixels.
            pixel_m: The ground side of one pixel, in metres.
        """
        super().__init__()
        span = side * pixel_m
        centres = (torch.arange(queries_side) + 0.5) * span / queries_side - span / 2
        north, east = torch.meshgrid(-centres, centres, indexing="ij")
        points = torch.stack([east, north], -1).flatten(0, 1)  # (Q, 2)
        self.attentive = AttentiveProbe(dim, heads, depth, classes + 1 + 4, points)
        self.register_buffer(
            "anchors", (points * points.new_tensor([1, -1]) + span / 2) / span, False
        )
        self.classes, self.side, self.matching_config = classes, side, matching_config

    def forward(self, context: Context) -> tuple[Tensor, Tensor]:
        """Return each query's category scores and box.

        Args:
            context: Every image's tokens, without their CLS.

        Returns:
            logits: Each query's category scores, no object last. (B, Q, K + 1)
            boxes: Each query's box centre and size over the image's side. (B, Q, 4)
        """
        held = self.attentive(context).float()  # (B, Q, K + 5)
        centre = self.anchors + held[..., -4:-2]
        return held[..., : self.classes + 1], torch.cat(
            [centre, held[..., -2:].sigmoid()], -1
        )

    def loss(
        self, output: tuple[Tensor, Tensor], targets: list[dict[str, Tensor]]
    ) -> Tensor:
        """Return DETR's matched loss.

        Args:
            output: Each query's category scores and box.
            targets: Each image's boxes in pixels, categories from 1 and crowd flags.

        Returns:
            loss: The matched classification and box terms. ()
        """
        return matched_box_loss(*output, targets, self.side, self.matching_config)

    def predict(self, output: tuple[Tensor, Tensor]) -> Detections:
        """Return every query's box, score and category.

        Args:
            output: Each query's category scores and box.

        Returns:
            detections: Each image's boxes in pixels, scores and categories from 1.
        """
        logits, boxes = output
        scores, labels = logits.softmax(-1)[..., :-1].max(-1)
        corners = box_convert(boxes, "cxcywh", "xyxy") * self.side
        return [
            {
                "boxes": held.cpu().numpy(),
                "scores": score.cpu().numpy(),
                "labels": (label + 1).cpu().numpy(),
            }
            for held, score, label in zip(corners, scores, labels, strict=True)
        ]
