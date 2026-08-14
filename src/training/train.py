"""
Stage: Preprocessing -> Training -> Validation -> Saved Model.

Trains a temporal sign classifier (GRU or Transformer, see
src/models/temporal_model.py) on extracted LSA64 keypoint sequences, using
the signer-independent split from data/splits/split_manifest.json.
Checkpoints the best validation-accuracy model to models_saved/best.pt
along with the label map and the training config, so inference can load
everything it needs from one directory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.temporal_model import build_model  # noqa: E402
from src.training.dataset import SignSequenceDataset, load_label_maps  # noqa: E402

SPLIT_PATH = ROOT / "data" / "splits" / "split_manifest.json"
SAVE_DIR = ROOT / "models_saved"


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for seq, mask, labels in loader:
            seq, mask, labels = seq.to(device), mask.to(device), labels.to(device)
            logits = model(seq, mask)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += loss.item() * seq.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_n += seq.size(0)
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="gru", choices=["gru", "transformer"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target_len", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    with open(SPLIT_PATH) as f:
        split = json.load(f)

    train_ds = SignSequenceDataset(split["splits"]["train"], target_len=args.target_len, augment=True)
    val_ds = SignSequenceDataset(split["splits"]["val"], target_len=args.target_len, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    _, class_to_name = load_label_maps()
    n_classes = len(class_to_name)
    input_dim = train_ds[0][0].shape[-1]

    model = build_model(args.arch, input_dim=input_dim, n_classes=n_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"arch={args.arch} input_dim={input_dim} n_classes={n_classes} n_params={n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    SAVE_DIR.mkdir(exist_ok=True)
    log_path = SAVE_DIR / f"train_log_{args.arch}.csv"
    history = []
    best_val_acc = -1.0
    epochs_since_improve = 0
    t0 = time.time()

    with open(log_path, "w") as logf:
        logf.write("epoch,train_loss,train_acc,val_loss,val_acc,lr,elapsed_s\n")
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
            scheduler.step(val_acc)
            cur_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0
            row = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                       val_loss=val_loss, val_acc=val_acc, lr=cur_lr, elapsed_s=elapsed)
            history.append(row)
            logf.write(f"{epoch},{train_loss:.4f},{train_acc:.4f},{val_loss:.4f},{val_acc:.4f},{cur_lr:.2e},{elapsed:.1f}\n")
            logf.flush()
            print(f"epoch {epoch:3d} | train_loss {train_loss:.4f} acc {train_acc:.3f} | "
                  f"val_loss {val_loss:.4f} acc {val_acc:.3f} | lr {cur_lr:.2e} | {elapsed:.0f}s")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_since_improve = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "arch": args.arch,
                        "input_dim": input_dim,
                        "n_classes": n_classes,
                        "class_to_name": class_to_name,
                        "target_len": args.target_len,
                        "val_acc": val_acc,
                        "epoch": epoch,
                    },
                    SAVE_DIR / "best.pt",
                )
            else:
                epochs_since_improve += 1
                if epochs_since_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs)")
                    break

    with open(SAVE_DIR / f"train_history_{args.arch}.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"Best val_acc={best_val_acc:.4f}. Saved to {SAVE_DIR / 'best.pt'}")


if __name__ == "__main__":
    main()
