"""Use the dense checkpoint to localize organs in one canonical CT volume."""
import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.dense_model import DenseModel, component_boxes
from prjiav.resampling import resample_hu
from prjiav.dense_train import predict


def localize(checkpoint, volume, affine, device, min_component_score=None):
    if min_component_score is not None and not 0 <= min_component_score <= 1:
        raise ValueError("min_component_score must be between 0 and 1")
    cuda = device.type == "cuda"
    memory_format = torch.channels_last_3d if cuda else torch.contiguous_format
    model = DenseModel().to(device=device, memory_format=memory_format)
    model.load_state_dict(checkpoint["model"])
    volume_shape = np.array(volume.shape)
    resized = resample_hu(volume, checkpoint["shape_xyz"], checkpoint.get("resampling", "linear"))
    ct = torch.from_numpy(np.rint(resized).astype(np.int16).transpose(2, 1, 0).copy())[None].to(device)
    probabilities = predict(model, ct, 1, memory_format, cuda)[0]
    boxes, scores, detected = component_boxes(probabilities, checkpoint["threshold"])
    organs = {}
    for organ, box, score, found in zip(ORGANS, boxes, scores, detected):
        bounds = box.reshape(2, 3) * volume_shape
        accepted = bool(found and (min_component_score is None or score >= min_component_score))
        organs[organ] = {
            "detected": accepted, "mean_component_score": float(score) if found else None,
            "box_voxel_half_open": bounds.tolist() if accepted else None,
            "box_ras_mm": physical_box(bounds, affine) if accepted else None,
        }
        if min_component_score is not None:
            organs[organ]["localization_status"] = ("localized" if accepted else
                                                   "indeterminate_low_score" if found else "no_component")
    return {"model": "dense-3d", "threshold": checkpoint["threshold"], "organs": organs}
