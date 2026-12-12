"""Use the dense checkpoint to localize organs in one canonical CT volume."""
import numpy as np
import torch

from prjiav.annotations import physical_box
from prjiav.cohort import ORGANS
from prjiav.dense_model import DenseModel, component_boxes
from prjiav.dense_prepare import resize
from prjiav.dense_train import predict


def localize(checkpoint, volume, affine, device):
    cuda = device.type == "cuda"
    memory_format = torch.channels_last_3d if cuda else torch.contiguous_format
    model = DenseModel().to(device=device, memory_format=memory_format)
    model.load_state_dict(checkpoint["model"])
    volume_shape = np.array(volume.shape)
    resized = resize(np.clip(volume, -1200, 2000), checkpoint["shape_xyz"], 1)
    ct = torch.from_numpy(np.rint(resized).astype(np.int16).transpose(2, 1, 0).copy())[None].to(device)
    probabilities = predict(model, ct, 1, memory_format, cuda)[0]
    boxes, scores, detected = component_boxes(probabilities, checkpoint["threshold"])
    organs = {}
    for organ, box, score, found in zip(ORGANS, boxes, scores, detected):
        bounds = box.reshape(2, 3) * volume_shape
        organs[organ] = {
            "detected": bool(found), "mean_component_score": float(score) if found else None,
            "box_voxel_half_open": bounds.tolist() if found else None,
            "box_ras_mm": physical_box(bounds, affine) if found else None,
        }
    return {"model": "dense-3d", "threshold": checkpoint["threshold"], "organs": organs}
