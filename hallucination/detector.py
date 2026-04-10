"""
hallucination/detector.py — Hallucination detection heuristics for CIFAR-10

Since CIFAR-10 has no bounding boxes, we use two proxy metrics:
  1. Center Bias Ratio (CBR)  — edge-vs-center activation ratio
  2. Activation Concentration Score (ACS) — spatial entropy of heatmap

Labels:
    "Reliable"              → correct + CBR < threshold AND ACS < threshold
    "Hallucinated"          → correct + (CBR ≥ threshold OR ACS ≥ threshold)
    "Severely Hallucinated" → wrong prediction (regardless of heatmap)
"""

import numpy as np
from scipy.stats import entropy as scipy_entropy


# ── Thresholds (tuned for 32×32 CIFAR-10 heatmaps) ──────────────────────────
# Thresholds calibrated for 32×32 CIFAR-10 heatmaps
# The CNN reduces 32×32 → 4×4 feature maps; upsampling back produces
# inherently high entropy, so thresholds must be set higher than for large images.
CBR_THRESHOLD = 0.45   # >45% activation in edge region → suspicious
ACS_THRESHOLD = 6.00   # spatial entropy > 6.0 → too diffuse for CIFAR-10


# ─────────────────────────────────────────────────────────────────────────────
# Metric 1 — Center Bias Ratio
# ─────────────────────────────────────────────────────────────────────────────

def center_bias_ratio(heatmap: np.ndarray, center_fraction: float = 0.50) -> float:
    """
    Fraction of total Grad-CAM activation that falls *outside* the center
    square of size (center_fraction * H) × (center_fraction * W).

    A high ratio means the model focuses on image edges → likely hallucination.

    Args:
        heatmap:         float32 (H, W) in [0, 1]
        center_fraction: size of the central region as fraction of H and W
    Returns:
        cbr: float in [0, 1]
    """
    H, W = heatmap.shape
    cy, cx = H // 2, W // 2
    h_half = int(H * center_fraction / 2)
    w_half = int(W * center_fraction / 2)

    center_patch = heatmap[
        cy - h_half : cy + h_half,
        cx - w_half : cx + w_half,
    ]

    total_act  = heatmap.sum() + 1e-8
    center_act = center_patch.sum()
    edge_act   = total_act - center_act

    return float(edge_act / total_act)


# ─────────────────────────────────────────────────────────────────────────────
# Metric 2 — Activation Concentration Score (spatial entropy)
# ─────────────────────────────────────────────────────────────────────────────

def activation_concentration_score(heatmap: np.ndarray) -> float:
    """
    Spatial Shannon entropy of the heatmap probability distribution.

    A concentrated heatmap (focused on one region) has low entropy.
    A diffuse heatmap (spread everywhere) has high entropy → poor reasoning.

    Args:
        heatmap: float32 (H, W) in [0, 1]
    Returns:
        acs: float ≥ 0  (nats)
    """
    flat = heatmap.flatten().astype(np.float64)
    flat_sum = flat.sum()
    if flat_sum < 1e-8:
        return 0.0
    prob_dist = flat / flat_sum
    # scipy entropy uses natural log by default
    return float(scipy_entropy(prob_dist + 1e-10))


# ─────────────────────────────────────────────────────────────────────────────
# Label assignment
# ─────────────────────────────────────────────────────────────────────────────

def classify_hallucination(
    correct: bool,
    cbr: float,
    acs: float,
    cbr_threshold: float = CBR_THRESHOLD,
    acs_threshold: float = ACS_THRESHOLD,
) -> str:
    """
    Return one of: "Reliable", "Hallucinated", "Severely Hallucinated".

    Logic:
        - Wrong prediction                          → Severely Hallucinated
        - Correct + (CBR ≥ cbr_thresh OR ACS ≥ acs_thresh) → Hallucinated
        - Correct + CBR < cbr_thresh AND ACS < acs_thresh  → Reliable

    Args:
        correct:       whether the predicted class matches the true label
        cbr:           Center Bias Ratio (0–1)
        acs:           Activation Concentration Score (nats)
        cbr_threshold: edge-activation threshold
        acs_threshold: entropy threshold
    Returns:
        label string
    """
    if not correct:
        return "Severely Hallucinated"
    if cbr >= cbr_threshold or acs >= acs_threshold:
        return "Hallucinated"
    return "Reliable"


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: score a single sample in one call
# ─────────────────────────────────────────────────────────────────────────────

def score_sample(
    heatmap: np.ndarray,
    predicted_class: int,
    true_class: int,
) -> dict:
    """
    Compute all metrics and return a dict ready to be written to CSV.

    Returns:
        {
            "cbr":    float,
            "acs":    float,
            "correct": bool,
            "hallucination_label": str,
        }
    """
    cbr = center_bias_ratio(heatmap)
    acs = activation_concentration_score(heatmap)
    correct = (predicted_class == true_class)
    label = classify_hallucination(correct, cbr, acs)
    return {
        "cbr":   round(cbr, 6),
        "acs":   round(acs, 6),
        "correct": correct,
        "hallucination_label": label,
    }
