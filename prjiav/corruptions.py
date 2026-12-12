"""Controlled intensity perturbations for research benchmarks."""
import numpy as np


def perturb_intensity(volume, *, gain=1.0, offset=0.0, clip=None, step=None):
    """Apply gain and offset, then optional clipping and quantization."""
    if not np.isfinite(gain) or not np.isfinite(offset) or gain <= 0:
        raise ValueError("Expected finite offset and positive finite gain")
    result = np.asarray(volume, dtype=np.float32) * gain + offset
    if clip is not None:
        lower, upper = clip
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError("Expected increasing finite clip bounds")
        result = np.clip(result, lower, upper)
    if step is not None:
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Expected positive finite quantization step")
        result = np.rint(result / step) * step
        if clip is not None:
            result = np.clip(result, lower, upper)
    return result
