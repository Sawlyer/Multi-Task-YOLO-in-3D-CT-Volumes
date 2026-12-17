"""Edge-aligned CT resampling with optional scale-aware antialiasing."""
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.sparse import csr_matrix

METHODS = ("linear", "gaussian", "lanczos")


def resize(volume, shape, order):
    scale = np.divide(volume.shape, shape)
    return affine_transform(volume, scale, offset=(scale - 1) / 2,
                            output_shape=shape, order=order, mode="nearest")


def _lanczos_axis(volume, axis, size, lobes=3):
    count = volume.shape[axis]
    if count == size:
        return volume
    ratio = count / size
    width = max(ratio, 1)
    centers = (np.arange(size) + .5) * ratio - .5
    radius = int(np.ceil(lobes * width))
    indices = np.floor(centers).astype(int)[:, None] + np.arange(-radius, radius + 1)
    distance = (centers[:, None] - indices) / width
    weights = np.sinc(distance) * np.sinc(distance / lobes)
    weights[np.abs(distance) >= lobes] = 0
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    # Clamp outside samples to the edge voxel.
    matrix = csr_matrix((weights.ravel(), (np.repeat(np.arange(size), weights.shape[1]),
                        indices.clip(0, count - 1).ravel())), shape=(size, count))
    moved = np.ascontiguousarray(np.moveaxis(volume, axis, 0))
    filtered = matrix @ moved.reshape(count, -1)
    return np.moveaxis(filtered.reshape((size,) + moved.shape[1:]), 0, axis)


def resample_hu(volume, shape, method="linear"):
    """Keep the original FOV and return float32 HU before storage rounding."""
    if method not in METHODS:
        raise ValueError(f"Unknown resampling method: {method}")
    volume = np.clip(np.asarray(volume, dtype=np.float32), -1200, 2000)
    if method == "lanczos":
        # Shrink early to limit intermediate arrays.
        for axis in sorted(range(volume.ndim), key=lambda i: shape[i] / volume.shape[i]):
            volume = _lanczos_axis(volume, axis, shape[axis])
        return np.clip(volume, -1200, 2000)
    if method == "gaussian":
        sigma = np.maximum(0, (np.divide(volume.shape, shape) - 1) / 2)
        volume = gaussian_filter(volume, sigma, mode="nearest")
    return resize(volume, shape, 1)


def output_affine(affine, source_shape, output_shape):
    """Map new voxel centers into the same physical FOV."""
    scale = np.divide(source_shape, output_shape)
    transform = np.eye(4)
    transform[:3, :3] = np.diag(scale)
    transform[:3, 3] = (scale - 1) / 2
    return affine @ transform
