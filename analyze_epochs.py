"""
analyze_epochs.py — Run Grad-CAM on saved checkpoints, detect hallucinations,
and produce CSV logs for the Streamlit dashboard.

Outputs:
    logs/predictions_log.csv   — per-sample rows
    logs/epoch_summary.csv     — per-epoch aggregated metrics
    outputs/epoch_XXX/         — heatmap overlay images
"""

import os
import sys
import csv
import random
import argparse
import glob

import numpy as np
import cv2
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from train import SimpleCNN
from gradcam.gradcam import GradCAM
from hallucination.detector import score_sample


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# ── Inverse normalisation for display ────────────────────────────────────────
MEAN = np.array([0.4914, 0.4822, 0.4465])
STD  = np.array([0.2023, 0.1994, 0.2010])


def tensor_to_rgb(t: torch.Tensor) -> np.ndarray:
    """Convert a normalised (C,H,W) tensor to a uint8 RGB image."""
    img = t.cpu().numpy().transpose(1, 2, 0)  # (H,W,3)
    img = img * STD + MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def get_test_loader(data_root: str = "data", batch_size: int = 1):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = torchvision.datasets.CIFAR10(root=data_root, train=False,
                                       download=True, transform=tf)
    return ds


def find_checkpoints(model_dir: str):
    """Return sorted list of (epoch_number, checkpoint_path) tuples."""
    pattern = os.path.join(model_dir, "cifar10_cnn_epoch*.pth")
    paths = sorted(glob.glob(pattern))
    result = []
    for p in paths:
        base = os.path.splitext(os.path.basename(p))[0]
        epoch_str = base.replace("cifar10_cnn_epoch", "")
        try:
            epoch = int(epoch_str)
            result.append((epoch, p))
        except ValueError:
            pass
    return result


def load_training_log(log_dir: str):
    """Load training_log.csv into a dict: {epoch -> {train_loss, val_loss, val_acc}}."""
    log_path = os.path.join(log_dir, "training_log.csv")
    result = {}
    if not os.path.exists(log_path):
        return result
    with open(log_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["epoch"])
            result[ep] = {
                "train_loss": float(row["train_loss"]),
                "val_loss":   float(row["val_loss"]),
                "val_acc":    float(row["val_acc"]),
            }
    return result


def analyse_checkpoint(
    ckpt_path: str,
    epoch: int,
    test_dataset,
    device: torch.device,
    n_samples: int,
    output_dir: str,
    pred_writer,
):
    """Run Grad-CAM on n_samples from test_dataset for a single checkpoint."""
    # ── Load model ────────────────────────────────────────────────────────
    model = SimpleCNN(num_classes=10).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ── Grad-CAM targeting block3[0] (the last Conv2d) ───────────────────
    cam = GradCAM(model, target_layer=model.block3[0])

    # ── Random sample selection ───────────────────────────────────────────
    indices = random.sample(range(len(test_dataset)), n_samples)

    os.makedirs(output_dir, exist_ok=True)

    for sample_idx, ds_idx in enumerate(indices):
        image_tensor, true_label = test_dataset[ds_idx]
        input_t = image_tensor.unsqueeze(0).to(device)

        # Predict
        pred_class, confidence = cam.predict(input_t)

        # Grad-CAM heatmap
        heatmap = cam.generate(input_t, class_idx=pred_class)

        # Hallucination metrics
        scores = score_sample(heatmap, pred_class, true_label)

        # Save overlay image
        img_rgb  = tensor_to_rgb(image_tensor)
        # Scale up 4× for visibility
        img_rgb_large     = cv2.resize(img_rgb,  (128, 128), interpolation=cv2.INTER_NEAREST)
        heatmap_large     = cv2.resize(heatmap,  (128, 128), interpolation=cv2.INTER_LINEAR)
        overlay           = GradCAM.overlay(heatmap_large, img_rgb_large)

        img_fname = f"sample{sample_idx:04d}_ds{ds_idx}_pred{pred_class}_true{true_label}.png"
        img_path  = os.path.join(output_dir, img_fname)
        # Save as RGB PNG (cv2 needs BGR)
        cv2.imwrite(img_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        # Write row to predictions_log.csv
        pred_writer.writerow({
            "epoch":             epoch,
            "dataset_idx":       ds_idx,
            "true_class_idx":    true_label,
            "true_class_name":   CIFAR10_CLASSES[true_label],
            "pred_class_idx":    pred_class,
            "pred_class_name":   CIFAR10_CLASSES[pred_class],
            "confidence":        round(confidence, 6),
            "cbr":               scores["cbr"],
            "acs":               scores["acs"],
            "correct":           scores["correct"],
            "hallucination_label": scores["hallucination_label"],
            "image_path":        os.path.abspath(img_path),
        })

    cam.remove_hooks()

    # ── Epoch-level metrics ───────────────────────────────────────────────
    return indices  # caller reads from CSV to compute rates


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser(description="Analyze checkpoints with Grad-CAM")
    parser.add_argument("--model_dir",   type=str, default="models")
    parser.add_argument("--log_dir",     type=str, default="logs")
    parser.add_argument("--output_dir",  type=str, default="outputs")
    parser.add_argument("--data_root",   type=str, default="data")
    parser.add_argument("--n_samples",   type=int, default=50,
                        help="Number of test samples per epoch checkpoint")
    args = parser.parse_args()

    os.makedirs(args.log_dir,    exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    device   = get_device()
    print(f"[INFO] Using device: {device}")

    test_ds  = get_test_loader(args.data_root)
    ckpts    = find_checkpoints(args.model_dir)
    train_log = load_training_log(args.log_dir)

    if not ckpts:
        print("[ERROR] No checkpoints found in", args.model_dir)
        print("        Run train.py first, or generate synthetic logs with generate_synthetic_logs.py")
        sys.exit(1)

    print(f"[INFO] Found {len(ckpts)} checkpoint(s): epochs {[e for e,_ in ckpts]}")

    # ── Open predictions_log.csv ──────────────────────────────────────────
    pred_log_path = os.path.join(args.log_dir, "predictions_log.csv")
    pred_fields = [
        "epoch", "dataset_idx", "true_class_idx", "true_class_name",
        "pred_class_idx", "pred_class_name", "confidence",
        "cbr", "acs", "correct", "hallucination_label", "image_path",
    ]
    summary_rows = []

    with open(pred_log_path, "w", newline="") as pred_f:
        pred_writer = csv.DictWriter(pred_f, fieldnames=pred_fields)
        pred_writer.writeheader()

        for epoch, ckpt_path in ckpts:
            print(f"\n[Epoch {epoch:3d}] Analysing {ckpt_path} ...")
            epoch_out = os.path.join(args.output_dir, f"epoch_{epoch:03d}")

            analyse_checkpoint(
                ckpt_path   = ckpt_path,
                epoch       = epoch,
                test_dataset= test_ds,
                device      = device,
                n_samples   = args.n_samples,
                output_dir  = epoch_out,
                pred_writer = pred_writer,
            )
            pred_f.flush()

    # ── Compute per-epoch summary from predictions_log.csv ───────────────
    import pandas as pd
    df = pd.read_csv(pred_log_path)

    for epoch, _ in ckpts:
        ep_df = df[df["epoch"] == epoch]
        n = len(ep_df)
        if n == 0:
            continue

        n_hallucinated  = (ep_df["hallucination_label"] == "Hallucinated").sum()
        n_severe        = (ep_df["hallucination_label"] == "Severely Hallucinated").sum()
        halluc_rate     = (n_hallucinated + n_severe) / n
        severe_rate     = n_severe / n

        tlog = train_log.get(epoch, {})
        val_acc  = tlog.get("val_acc",  ep_df["correct"].mean())
        val_loss = tlog.get("val_loss", 0.0)

        trustworthiness = val_acc * (1.0 - halluc_rate)

        summary_rows.append({
            "epoch":                    epoch,
            "val_acc":                  round(val_acc, 6),
            "val_loss":                 round(val_loss, 6),
            "hallucination_rate":       round(halluc_rate, 6),
            "severe_hallucination_rate": round(severe_rate, 6),
            "trustworthiness_score":    round(trustworthiness, 6),
            "n_samples":                n,
        })

    summary_path = os.path.join(args.log_dir, "epoch_summary.csv")
    with open(summary_path, "w", newline="") as f:
        fields = ["epoch", "val_acc", "val_loss", "hallucination_rate",
                  "severe_hallucination_rate", "trustworthiness_score", "n_samples"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n[INFO] Predictions log : {pred_log_path}")
    print(f"[INFO] Epoch summary   : {summary_path}")
    print("[INFO] Analysis complete.")


if __name__ == "__main__":
    main()
