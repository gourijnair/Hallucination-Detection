"""
generate_synthetic_logs.py — Create realistic synthetic CSV logs and placeholder
heatmap images so the Streamlit dashboard can be previewed without running training.

Usage:
    python generate_synthetic_logs.py
"""

import os
import csv
import random
import colorsys

import numpy as np
import pandas as pd
import cv2

random.seed(42)
np.random.seed(42)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

EPOCHS_WITH_CKPT = list(range(5, 31, 5))   # 5,10,15,20,25,30
N_SAMPLES        = 50                        # samples per epoch
LOGS_DIR         = "logs"
OUTPUTS_DIR      = "outputs"

os.makedirs(LOGS_DIR,    exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Simulated learning curves (realistic CIFAR-10 trajectories)
# ─────────────────────────────────────────────────────────────────────────────

def sigmoid_curve(epochs, start, end, steepness=0.2, midpoint=15):
    """Smooth S-curve from start to end."""
    x = np.arange(1, epochs + 1, dtype=float)
    sig = 1 / (1 + np.exp(-steepness * (x - midpoint)))
    return start + (end - start) * sig


MAX_EPOCHS  = 30
all_epochs  = np.arange(1, MAX_EPOCHS + 1)
train_acc   = sigmoid_curve(MAX_EPOCHS, 0.35, 0.92) + np.random.normal(0, 0.008, MAX_EPOCHS)
val_acc     = sigmoid_curve(MAX_EPOCHS, 0.30, 0.82) + np.random.normal(0, 0.010, MAX_EPOCHS)
train_loss  = 2.3 * np.exp(-0.09 * all_epochs) + np.random.normal(0, 0.02, MAX_EPOCHS)
val_loss    = 2.5 * np.exp(-0.07 * all_epochs) + np.random.normal(0, 0.03, MAX_EPOCHS)

# Hallucination decreases but stays non-zero
hall_rate   = 0.55 * np.exp(-0.06 * all_epochs) + 0.12 + np.random.normal(0, 0.015, MAX_EPOCHS)
hall_rate   = np.clip(hall_rate, 0, 1)
sev_rate    = hall_rate * 0.35 + np.random.normal(0, 0.01, MAX_EPOCHS)
sev_rate    = np.clip(sev_rate, 0, hall_rate)
trust_score = val_acc * (1 - hall_rate)

train_acc = np.clip(train_acc, 0, 1)
val_acc   = np.clip(val_acc, 0, 1)

# Synthetic curves for ViT (perhaps slightly lower accuracy/more overfitting to show contrast)
vit_train_acc = sigmoid_curve(MAX_EPOCHS, 0.25, 0.88, steepness=0.15, midpoint=18) + np.random.normal(0, 0.008, MAX_EPOCHS)
vit_val_acc   = sigmoid_curve(MAX_EPOCHS, 0.25, 0.75, steepness=0.15, midpoint=18) + np.random.normal(0, 0.010, MAX_EPOCHS)
vit_train_loss = 2.4 * np.exp(-0.08 * all_epochs) + np.random.normal(0, 0.02, MAX_EPOCHS)
vit_val_loss   = 2.6 * np.exp(-0.06 * all_epochs) + np.random.normal(0, 0.03, MAX_EPOCHS)
vit_train_acc = np.clip(vit_train_acc, 0, 1)
vit_val_acc   = np.clip(vit_val_acc, 0, 1)

# ── 1. training_log.csv ───────────────────────────────────────────────────────
tlog_path = os.path.join(LOGS_DIR, "training_log.csv")
with open(tlog_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
    for i, ep in enumerate(all_epochs):
        w.writerow([int(ep),
                    round(float(train_loss[i]), 6),
                    round(float(train_acc[i]),  6),
                    round(float(val_loss[i]),   6),
                    round(float(val_acc[i]),    6)])
print(f"[OK] {tlog_path}")

vit_log_path = os.path.join(LOGS_DIR, "vit_training_log.csv")
with open(vit_log_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
    for i, ep in enumerate(all_epochs):
        w.writerow([int(ep),
                    round(float(vit_train_loss[i]), 6),
                    round(float(vit_train_acc[i]),  6),
                    round(float(vit_val_loss[i]),   6),
                    round(float(vit_val_acc[i]),    6)])
print(f"[OK] {vit_log_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-epoch colour palette (hue varies by class for synthetic images)
# ─────────────────────────────────────────────────────────────────────────────

def make_synthetic_overlay(true_cls: int, pred_cls: int, hue_shift: float = 0) -> np.ndarray:
    """
    Create a 128×128 synthetic 'heatmap overlay' image:
    - Solid class colour background
    - Jet-coloured Gaussian blob (simulating Grad-CAM)
    """
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)

    # Background tint from class hue
    hue = (true_cls / 10.0 + hue_shift) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.15, 0.6)
    canvas[:] = (int(r * 255), int(g * 255), int(b * 255))

    # Gaussian heatmap blob
    cx = random.randint(30, 98)
    cy = random.randint(30, 98)
    sigma = random.randint(12, 30)
    Y, X = np.ogrid[:128, :128]
    blob = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
    blob_uint8 = (blob * 255).astype(np.uint8)
    colormap   = cv2.applyColorMap(blob_uint8, cv2.COLORMAP_JET)
    overlay    = cv2.addWeighted(canvas, 0.55, colormap, 0.45, 0)

    # Class label text
    label = CIFAR10_CLASSES[pred_cls][:4].upper()
    cv2.putText(overlay, label, (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


# ── 2. predictions_log.csv + heatmap images ──────────────────────────────────
pred_rows = []

for epoch in EPOCHS_WITH_CKPT:
    ep_out = os.path.join(OUTPUTS_DIR, f"epoch_{epoch:03d}")
    os.makedirs(ep_out, exist_ok=True)

    hall_rate_ep  = float(hall_rate[epoch - 1])
    sev_rate_ep   = float(sev_rate[epoch - 1])
    val_acc_ep    = float(val_acc[epoch - 1])

    for sample_idx in range(N_SAMPLES):
        true_cls = random.randint(0, 9)

        # Accuracy-driven correctness
        correct = random.random() < val_acc_ep
        pred_cls = true_cls if correct else random.choice([c for c in range(10) if c != true_cls])

        confidence = random.uniform(0.55, 0.99) if correct else random.uniform(0.20, 0.65)

        # Metrics trend: random but correlated with hallucination rate
        if correct:
            base_cbr = np.random.normal(hall_rate_ep * 0.6, 0.08)
            base_acs = np.random.normal(3.5 * hall_rate_ep, 0.4)
        else:
            base_cbr = np.random.normal(0.55, 0.1)
            base_acs = np.random.normal(4.2, 0.5)

        cbr = float(np.clip(base_cbr, 0, 1))
        acs = float(np.clip(base_acs, 0, 8))

        if not correct:
            label = "Severely Hallucinated"
        elif cbr >= 0.40 or acs >= 3.50:
            label = "Hallucinated"
        else:
            label = "Reliable"

        # Save synthetic image
        img  = make_synthetic_overlay(true_cls, pred_cls, hue_shift=epoch * 0.03)
        fname = f"sample{sample_idx:04d}_ds{sample_idx}_pred{pred_cls}_true{true_cls}.png"
        fpath = os.path.join(ep_out, fname)
        cv2.imwrite(fpath, img)

        pred_rows.append({
            "epoch":             epoch,
            "dataset_idx":       sample_idx,
            "true_class_idx":    true_cls,
            "true_class_name":   CIFAR10_CLASSES[true_cls],
            "pred_class_idx":    pred_cls,
            "pred_class_name":   CIFAR10_CLASSES[pred_cls],
            "confidence":        round(confidence, 6),
            "cbr":               round(cbr, 6),
            "acs":               round(acs, 6),
            "correct":           correct,
            "hallucination_label": label,
            "image_path":        os.path.abspath(fpath),
        })

pred_df = pd.DataFrame(pred_rows)
pred_log_path = os.path.join(LOGS_DIR, "predictions_log.csv")
pred_df.to_csv(pred_log_path, index=False)
print(f"[OK] {pred_log_path}")


# ── 3. epoch_summary.csv ─────────────────────────────────────────────────────
summary_rows = []
for i, epoch in enumerate(all_epochs):
    if epoch not in EPOCHS_WITH_CKPT:
        continue
    ep_df = pred_df[pred_df["epoch"] == epoch]
    n = len(ep_df)
    n_hall  = (ep_df["hallucination_label"].isin(["Hallucinated", "Severely Hallucinated"])).sum()
    n_sev   = (ep_df["hallucination_label"] == "Severely Hallucinated").sum()
    h_rate  = n_hall / n if n > 0 else 0
    s_rate  = n_sev  / n if n > 0 else 0
    v_acc   = float(val_acc[i])
    v_loss  = float(val_loss[i])
    trust   = v_acc * (1 - h_rate)

    summary_rows.append({
        "epoch":                     int(epoch),
        "val_acc":                   round(v_acc, 6),
        "val_loss":                  round(v_loss, 6),
        "hallucination_rate":        round(h_rate, 6),
        "severe_hallucination_rate": round(s_rate, 6),
        "trustworthiness_score":     round(trust, 6),
        "n_samples":                 n,
    })

summary_path = os.path.join(LOGS_DIR, "epoch_summary.csv")
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
print(f"[OK] {summary_path}")

print("\n✅  Synthetic logs generated successfully.")
print("   Launch the dashboard with:\n   streamlit run dashboard/app.py")
