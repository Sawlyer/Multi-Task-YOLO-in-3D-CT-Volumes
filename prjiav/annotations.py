"""Geometry helpers for simulated truncation and physical bounding regions."""
import numpy as np


def crop_pair(ct, mask, bounds):
    """Crop aligned arrays and measure the fraction of labeled voxels retained."""
    if ct.ndim != 3 or ct.shape != mask.shape or len(bounds) != 3:
        raise ValueError("Expected aligned 3D arrays and three pairs of crop bounds")
    if any(not 0 <= lo < hi <= size for (lo, hi), size in zip(bounds, ct.shape)):
        raise ValueError("Crop bounds must be inside the source grid")
    index = tuple(slice(lo, hi) for lo, hi in bounds)
    cropped = mask[index]
    total = np.count_nonzero(mask)
    fraction = np.count_nonzero(cropped) / total if total else None
    return ct[index], cropped, fraction


def physical_box(bounds, affine):
    """Return world-axis bounds enclosing all eight voxel-box corners."""
    low, high = np.asarray(bounds, dtype=float) - 0.5
    corners = np.array([[x, y, z] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    affine = np.asarray(affine)
    world = corners @ affine[:3, :3].T + affine[:3, 3]
    return [world.min(axis=0).tolist(), world.max(axis=0).tolist()]
