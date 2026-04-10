"""
train.py — Train a simple 3-layer CNN on CIFAR-10
Saves checkpoints every 5 epochs, logs accuracy/loss per epoch to CSV.
"""

import os
import csv
import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────

class SimpleCNN(nn.Module):
    """
    3-block CNN:
        Conv2d → BatchNorm → ReLU → MaxPool  (×3)
        Flatten → FC(512) → ReLU → Dropout → FC(10)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 32×16×16
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 64×8×8
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 128×4×4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────

def get_loaders(data_root: str, batch_size: int = 128):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    train_ds = torchvision.datasets.CIFAR10(root=data_root, train=True,
                                            download=True, transform=train_tf)
    test_ds  = torchvision.datasets.CIFAR10(root=data_root, train=False,
                                            download=True, transform=test_tf)
    # num_workers=0 avoids multiprocessing spawn issues on macOS Python 3.14
    # pin_memory=False is required for MPS (Apple Silicon)
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, test_loader



# ─────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


# ─────────────────────────────────────────────
# Device selection (CUDA → MPS → CPU)
# ─────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train SimpleCNN on CIFAR-10")
    parser.add_argument("--epochs",       type=int,   default=30,   help="Number of training epochs")
    parser.add_argument("--batch_size",   type=int,   default=128,  help="Batch size")
    parser.add_argument("--lr",           type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data_root",    type=str,   default="data", help="CIFAR-10 data directory")
    parser.add_argument("--model_dir",    type=str,   default="models", help="Directory to save checkpoints")
    parser.add_argument("--log_dir",      type=str,   default="logs", help="Directory to save logs")
    parser.add_argument("--checkpoint_interval", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--smoke_test",   action="store_true", help="Run a quick 1-epoch test")
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 1

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.log_dir,   exist_ok=True)

    device = get_device()
    print(f"[INFO] Using device: {device}")

    train_loader, test_loader = get_loaders(args.data_root, args.batch_size)

    model     = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    log_path = os.path.join(args.log_dir, "training_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    print(f"[INFO] Training for {args.epochs} epoch(s)...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"TrainLoss={train_loss:.4f}  TrainAcc={train_acc*100:.2f}%  "
              f"ValLoss={val_loss:.4f}  ValAcc={val_acc*100:.2f}%  "
              f"({elapsed:.1f}s)")

        # Append to CSV
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, round(train_loss, 6), round(train_acc, 6),
                             round(val_loss, 6), round(val_acc, 6)])

        # Save checkpoint every N epochs and at the final epoch
        if epoch % args.checkpoint_interval == 0 or epoch == args.epochs:
            ckpt_path = os.path.join(args.model_dir, f"cifar10_cnn_epoch{epoch:03d}.pth")
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc":     val_acc,
                "val_loss":    val_loss,
            }, ckpt_path)
            print(f"  → Checkpoint saved: {ckpt_path}")

    print(f"\n[INFO] Training complete. Log saved to {log_path}")


if __name__ == "__main__":
    main()
