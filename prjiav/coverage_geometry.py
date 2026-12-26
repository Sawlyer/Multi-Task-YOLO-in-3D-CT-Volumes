"""Lightweight coverage-only correction from existing detections and logits."""

import numpy as np

from prjiav.research_policy import proposals


def centered_logits(row):
    logits = np.asarray(row["coverage_logits"], dtype=np.float32)
    if logits.shape != (4, 3):
        raise ValueError("Expected four organ coverage logit vectors")
    return logits - logits.mean(axis=1, keepdims=True)


def geometry_features(row, config, boxes=None):
    """Four organ rows; no masks, target boxes or additional image pass."""
    count = config["count"]
    if count < 4:
        raise ValueError("Geometry features require at least four sampled planes")
    whole = centered_logits(row)
    identity = np.eye(4, dtype=np.float32)
    boxes = proposals(row, config) if boxes is None else boxes
    features = []
    for i, records in enumerate(row["detections"]):
        score = np.zeros(count, dtype=np.float32)
        area = np.zeros(count, dtype=np.float32)
        for z, confidence, box in records:
            if confidence > score[z]:
                score[z] = confidence
                area[z] = max(0., box[2]-box[0]) * max(0., box[3]-box[1])
        peak = max(float(area.max()), 1e-8)
        mass = max(float(score.sum()), 1e-8)
        edge_count = max(2, round(count * .075))
        # Bounding-box section near each scan boundary, normalized by peak section.
        edge = np.asarray([score[:edge_count].max(), score[-edge_count:].max(),
                           score[0], score[-1], area[:edge_count].max()/peak,
                           area[-edge_count:].max()/peak, area[0]/peak, area[-1]/peak], dtype=np.float32)
        profile = np.concatenate((np.array([score.max(), score.mean(), area.max(), area.mean(),
                                            np.dot(score, np.linspace(0, 1, count))/mass]),
                                  np.array([(score >= t).mean() for t in (.05, .1, .25, .5)]), edge))
        # Reconstruct using the frozen localization policy. These features cannot change its output.
        candidate = boxes[i]
        if candidate is None:
            extent = np.zeros(13, dtype=np.float32)
        else:
            xyz = np.asarray(candidate["box"], dtype=np.float32)
            delta = xyz[3:] - xyz[:3]
            extent = np.concatenate((np.array([1., candidate["score"], candidate["peak"], candidate["planes"]/count]),
                                     xyz, delta))
        # Other organs provide context without knowing target anatomy or mask presence.
        context = np.delete(whole, i, axis=0).mean(axis=0)
        features.append(np.concatenate((whole[i], identity[i], profile, extent, context)))
    return np.asarray(features, dtype=np.float32)


def matrix(row, config, mode, boxes=None):
    if mode == "logits":
        return np.concatenate((centered_logits(row), np.eye(4, dtype=np.float32)), axis=1)
    if mode == "geometry":
        return geometry_features(row, config, boxes)
    raise ValueError(f"Unknown geometry feature mode: {mode}")


def geometry_logits(row, bundle, boxes=None):
    """Return corrected coverage logits only; preserve detection/HU predictions."""
    features = matrix(row, bundle["config"], bundle["mode"], boxes)
    standardized = np.clip((features - np.asarray(bundle["mean"], dtype=np.float32)) /
                           np.asarray(bundle["scale"], dtype=np.float32), -8, 8)
    for index, layer in enumerate(bundle["layers"]):
        standardized = standardized @ np.asarray(layer["weight"], dtype=np.float32).T + np.asarray(layer["bias"], dtype=np.float32)
        if index + 1 < len(bundle["layers"]):
            standardized = np.maximum(standardized, 0.)
    if bundle["residual"]:
        standardized += centered_logits(row)
    return standardized


def predict_proba(row, bundle, boxes=None):
    logits = geometry_logits(row, bundle, boxes)
    exponent = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exponent / exponent.sum(axis=-1, keepdims=True)


def apply_geometry(row, bundle, boxes=None):
    """Return a new row with corrected coverage fields; all other fields retained."""
    logits = geometry_logits(row, bundle, boxes)
    return {**row, "coverage_logits": logits.tolist(), "coverage_prediction": logits.argmax(axis=-1).tolist()}
