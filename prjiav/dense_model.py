"""Compact 3D encoder-decoder for organ localization from voxel supervision."""
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from prjiav.cohort import ORGANS


def block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
        nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
    )


class DenseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = block(2, 12, 2)
        self.down1 = block(12, 24, 2)
        self.down2 = block(24, 48, 2)
        self.down3 = block(48, 64, 2)
        self.up2 = block(64 + 48, 48)
        self.up1 = block(48 + 24, 24)
        self.up0 = block(24 + 12, 12)
        self.head = nn.Conv3d(12, len(ORGANS), 1)

    def forward(self, image):
        skip0 = self.stem(image)
        skip1 = self.down1(skip0)
        skip2 = self.down2(skip1)
        x = self.down3(skip2)
        for skip, decoder in ((skip2, self.up2), (skip1, self.up1), (skip0, self.up0)):
            x = decoder(torch.cat((F.interpolate(x, size=skip.shape[-3:], mode="trilinear",
                                                  align_corners=False), skip), dim=1))
        return self.head(x)


def windows(ct):
    ct = ct.unsqueeze(1).float()
    return torch.cat(((ct.clamp(-200, 300) - 50) / 250, ct.clamp(-1000, 1000) / 1000), dim=1)


def dense_loss(logits, mask, known):
    logits = logits.float()
    spatial = (2, 3, 4)
    probabilities = logits.sigmoid()
    overlap = (probabilities * mask).sum(spatial)
    dice = (2 * overlap + 1) / (probabilities.sum(spatial) + mask.sum(spatial) + 1)
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    bce = (bce * (1 + 2 * mask)).mean(spatial)
    return ((1 - dice + bce) * known).sum() / known.sum().clamp_min(1)


def component_boxes(volume, threshold):
    """Convert the largest 6-connected region of each ZYX map to normalized XYZ."""
    boxes = np.zeros((len(volume), 6), dtype=np.float32)
    scores = np.zeros(len(volume), dtype=np.float32)
    detected = np.zeros(len(volume), dtype=bool)
    for organ, probabilities in enumerate(volume):
        components, count = ndimage.label(probabilities >= threshold)
        if not count:
            continue
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        label = int(sizes.argmax())
        region = ndimage.find_objects(components)[label - 1]
        xyz = region[::-1]
        boxes[organ] = (np.array([[s.start for s in xyz], [s.stop for s in xyz]])
                        / np.array(probabilities.shape[::-1])).ravel()
        scores[organ] = float(probabilities[region][components[region] == label].mean())
        detected[organ] = True
    return boxes, scores, detected
