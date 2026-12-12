"""Comparable fixed-slot PyTorch baselines for volumetric CT quality control."""
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("2.5d", "3d", "yolo-2.5d", "yolo-3d")


class PilotModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown model mode: {mode}")
        self.mode = mode
        self.slice_model = mode.endswith("2.5d")
        if mode.startswith("yolo-"):
            from prjiav.yolo_encoder import build_yolo_encoder
            self.encoder, channels = build_yolo_encoder(mode.removeprefix("yolo-"))
        else:
            channels = 24
            conv = nn.Conv2d if self.slice_model else nn.Conv3d
            self.encoder = nn.Sequential(
                conv(3 if self.slice_model else 1, 8, 3, stride=2, padding=1), nn.SiLU(),
                conv(8, 16, 3, stride=2, padding=1), nn.SiLU(),
                conv(16, channels, 3, stride=2, padding=1), nn.SiLU(),
            )
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(channels * 4 * 3 * 3, 128), nn.SiLU())
        self.box = nn.Linear(128, 24)
        self.presence = nn.Linear(128, 4)
        self.completeness = nn.Linear(128, 12)
        self.quality = nn.Linear(128, 5)

    def forward(self, image):
        if self.slice_model:
            padded = F.pad(image, (0, 0, 0, 0, 1, 1), mode="replicate")
            slices = padded.squeeze(1).unfold(1, 3, 2).permute(0, 1, 4, 2, 3)
            batch, depth, channels, height, width = slices.shape
            encoded = self.encoder(slices.reshape(batch * depth, channels, height, width))
            features = encoded.reshape(batch, depth, *encoded.shape[1:]).transpose(1, 2)
        else:
            features = self.encoder(image)
        hidden = self.shared(F.adaptive_avg_pool3d(features, (4, 3, 3)))
        box = self.box(hidden).reshape(-1, 4, 2, 3).sigmoid().sort(dim=2).values
        return (box.flatten(2), self.presence(hidden),
                self.completeness(hidden).reshape(-1, 4, 3), self.quality(hidden))


def loss(prediction, batch, multitask=True):
    box, presence, completeness, quality = prediction
    target = batch["present"]
    available = target >= 0
    visible = target == 1
    presence_loss = (F.binary_cross_entropy_with_logits(
        presence, target.clamp_min(0).float(), reduction="none"
    ) * available).sum() / available.sum().clamp_min(1)
    box_loss = (F.smooth_l1_loss(box, batch["boxes"], reduction="none").mean(-1)
                * visible).sum() / visible.sum().clamp_min(1)
    objective = presence_loss + 5 * box_loss
    if multitask:
        labels = batch["completeness"]
        completeness_loss = F.cross_entropy(
            completeness.transpose(1, 2), labels, ignore_index=-1, reduction="sum"
        ) / (labels >= 0).sum().clamp_min(1)
        objective = objective + completeness_loss + F.cross_entropy(quality, batch["quality"])
    return objective
