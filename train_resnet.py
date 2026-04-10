import os
import csv
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from resnet import get_resnet18

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def get_loaders(data_root="data", batch_size=128):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train_ds = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_tf)
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0), \
           DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        total_correct += (outputs.argmax(1) == targets).sum().item()
        total_samples += inputs.size(0)
    return total_loss / total_samples, total_correct / total_samples

@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        total_correct += (outputs.argmax(1) == targets).sum().item()
        total_samples += inputs.size(0)
    return total_loss / total_samples, total_correct / total_samples

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    device = get_device()
    train_loader, test_loader = get_loaders(batch_size=args.batch_size)
    
    model = get_resnet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    log_path = "logs/resnet_training_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch","train_loss","train_acc","val_loss","val_acc"])
        
    print(f"Training ResNet-18 for {args.epochs} epochs on {device}...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = eval_epoch(model, test_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch:02d}/{args.epochs} | TrAcc: {tr_acc*100:.2f}% | ValAcc: {va_acc*100:.2f}% | Time: {time.time()-t0:.1f}s")
        
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(tr_loss,6), round(tr_acc,6), round(va_loss,6), round(va_acc,6)])
            
        ckpt_path = f"models/cifar10_resnet_epoch{epoch:03d}.pth"
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_acc": va_acc,
            "val_loss": va_loss
        }, ckpt_path)
        print(f"Saved {ckpt_path}")

if __name__ == "__main__":
    main()
