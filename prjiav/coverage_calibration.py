"""Lightweight coverage-only calibration on existing joint YOLO logits."""

import numpy as np


def predict_coverage(logits, config, presence=None):
    """Return coverage labels, preserving the organ axis and detector/HU outputs."""
    logits = np.asarray(logits, dtype=np.float64)
    method = config['method']
    if method == 'identity':
        return logits.argmax(-1)
    if method in ('global_bias', 'organ_bias'):
        return (logits + np.asarray(config['bias'])).argmax(-1)
    if method == 'uncertain_partial':
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        pred = probabilities.argmax(-1)
        confidence = probabilities.max(-1)
        max_confidence, min_partial = config['thresholds']
        if presence is None:
            raise ValueError('Presence required for uncertainty rule')
        present = np.asarray(presence, dtype=bool)
        partial = present & (pred != 1) & (confidence < max_confidence) & (probabilities[..., 1] > min_partial)
        outside = ~present & (pred != 2) & (confidence < max_confidence)
        return np.where(partial, 1, np.where(outside, 2, pred))
    first, second = config['thresholds']
    if method == 'ordinal':
        cropped = np.logaddexp(logits[..., 1], logits[..., 2]) - logits[..., 0] > first
        outside = logits[..., 2] - logits[..., 1] > second
        return np.where(cropped, np.where(outside, 2, 1), 0)
    if method == 'outside_first':
        outside = logits[..., 2] - np.logaddexp(logits[..., 0], logits[..., 1]) > first
        partial = logits[..., 1] - logits[..., 0] > second
        return np.where(outside, 2, np.where(partial, 1, 0))
    raise ValueError(f'Unknown calibration method: {method}')
