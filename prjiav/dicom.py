"""Load a classic single-frame CT series in a regular 3D grid."""
import numpy as np


def load_series(paths):
    """Return scaled voxel intensities and an affine in RAS millimetres."""
    import pydicom

    slices = [pydicom.dcmread(path) for path in paths]
    if len(slices) < 2:
        raise ValueError("Expected at least two CT slices")
    reference = slices[0]
    orientation = np.asarray(reference.ImageOrientationPatient, dtype=float)
    column_direction, row_direction = orientation.reshape(2, 3)
    normal = np.cross(column_direction, row_direction)
    spacing = np.asarray(reference.PixelSpacing, dtype=float)
    if not np.allclose([np.linalg.norm(column_direction), np.linalg.norm(row_direction),
                        np.linalg.norm(normal)], 1, atol=1e-4) or np.any(spacing <= 0):
        raise ValueError("Invalid slice orientation or pixel spacing")
    identity = (reference.SeriesInstanceUID, reference.FrameOfReferenceUID,
                reference.Rows, reference.Columns)
    positioned = []
    for ds in slices:
        if (ds.Modality != "CT" or int(ds.get("NumberOfFrames", 1)) != 1
                or (ds.SeriesInstanceUID, ds.FrameOfReferenceUID, ds.Rows, ds.Columns)
                != identity
                or not np.allclose(ds.ImageOrientationPatient, orientation, atol=1e-4)
                or not np.allclose(ds.PixelSpacing, spacing, atol=1e-4)):
            raise ValueError("Expected one CT series with consistent slice geometry")
        origin = np.asarray(ds.ImagePositionPatient, dtype=float)
        positioned.append((float(origin @ normal), origin, ds))
    positioned.sort(key=lambda item: item[0])
    positions = np.stack([origin for _, origin, _ in positioned])
    steps = np.diff(positions, axis=0)
    z = steps.mean(axis=0)
    if z @ normal <= 1e-4 or not np.allclose(steps, z, atol=1e-3, rtol=0):
        raise ValueError("Duplicate or irregular slice positions")
    volumes = []
    for _, _, ds in positioned:
        if "ModalityLUTSequence" in ds or str(ds.get("RescaleType", "HU")) != "HU":
            raise ValueError("Expected linear CT rescaling to HU")
        slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        if not np.isfinite([slope, intercept]).all() or slope == 0:
            raise ValueError("Invalid DICOM intensity rescaling")
        volumes.append(ds.pixel_array.astype(np.float32) * slope + intercept)
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack(
        (row_direction * spacing[0], column_direction * spacing[1], z)
    )
    affine[:3, 3] = positions[0]
    affine[:2] *= -1
    return np.stack(volumes, axis=2), affine
