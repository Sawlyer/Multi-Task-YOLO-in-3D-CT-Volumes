"""Use the sequential YOLO11n backbone through SPPF for volumetric CT pilots."""
from torch import nn


def volumetric_layers(module):
    """Rebuild spatial layers with depth as a third spatial axis."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            kernel, stride, padding, dilation = child.kernel_size, child.stride, child.padding, child.dilation
            replacement = nn.Conv3d(child.in_channels, child.out_channels, (kernel[0], *kernel),
                                    (stride[0], *stride), (padding[0], *padding),
                                    (dilation[0], *dilation), child.groups, child.bias is not None,
                                    child.padding_mode)
        elif isinstance(child, nn.BatchNorm2d):
            replacement = nn.BatchNorm3d(child.num_features, child.eps, child.momentum,
                                         child.affine, child.track_running_stats)
        elif isinstance(child, nn.MaxPool2d):
            replacement = nn.MaxPool3d(child.kernel_size, child.stride, child.padding,
                                       child.dilation, child.return_indices, child.ceil_mode)
        else:
            volumetric_layers(child)
            continue
        setattr(module, name, replacement)


def build_yolo_encoder(mode):
    from ultralytics.nn.tasks import parse_model, yaml_model_load

    config = yaml_model_load("yolo11n.yaml")
    backbone = config["backbone"][:10]
    expected = ["Conv", "Conv", "C3k2", "Conv", "C3k2", "Conv", "C3k2", "Conv", "C3k2", "SPPF"]
    if [layer[2] for layer in backbone] != expected or any(layer[0] != -1 for layer in backbone):
        raise ValueError("Unsupported YOLO11n backbone")
    config.update(backbone=backbone, head=[])
    is_3d = mode == "3d"
    encoder, _ = parse_model(config, ch=1 if is_3d else 3, verbose=False)
    if is_3d:
        volumetric_layers(encoder)
    return encoder, encoder[-1].cv2.conv.out_channels
