"""
Stage: Saved Model -> Evaluation.

Loads models_saved/best.pt, runs it over the held-out TEST signers
(9-10, never seen during training or model selection), and computes
accuracy/precision/recall/F1/confusion-matrix/per-class metrics plus
inference latency & FPS. Writes models_saved/eval_report.json, which is
the ONLY source the backend's /api/metrics endpoint reads from — nothing
here is hand-typed or fabricated.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.temporal_model import build_model  # noqa: E402
from src.training.dataset import SignSequenceDataset  # noqa: E402

SPLIT_PATH = ROOT / "data" / "splits" / "split_manifest.json"
SAVE_DIR = ROOT / "models_saved"
CKPT_PATH = SAVE_DIR / "best.pt"


def main():
    device = torch.device("cpu")  # latency numbers should reflect realistic deployment (CPU laptop)

    # weights_only=True as defense-in-depth; see src/inference/predictor.py for
    # why this isn't a complete guarantee on the pinned torch==2.2.2.
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    class_to_name = {int(k): v for k, v in ckpt["class_to_name"].items()}
    n_classes = ckpt["n_classes"]
    labels_sorted = [class_to_name[i] for i in range(n_classes)]

    model = build_model(ckpt["arch"], input_dim=ckpt["input_dim"], n_classes=n_classes)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    with open(SPLIT_PATH) as f:
        split = json.load(f)
    test_records = split["splits"]["test"]

    test_ds = SignSequenceDataset(test_records, target_len=ckpt["target_len"], augment=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    all_preds, all_labels, latencies_ms = [], [], []
    with torch.no_grad():
        for seq, mask, label in test_loader:
            seq, mask = seq.to(device), mask.to(device)
            t0 = time.perf_counter()
            logits = model(seq, mask)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pred = logits.argmax(dim=1).item()
            all_preds.append(pred)
            all_labels.append(label.item())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    latencies_ms = np.array(latencies_ms)

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(n_classes)), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(n_classes)))

    per_class = [
        {
            "sign": labels_sorted[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(n_classes)
    ]

    report = {
        "eval_split": {
            "test_signers": split["policy"]["test_signers"],
            "n_test_clips": len(test_records),
        },
        "arch": ckpt["arch"],
        "trained_epoch": ckpt["epoch"],
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": {"labels": labels_sorted, "matrix": cm.tolist()},
        "latency_ms": {
            "mean": float(latencies_ms.mean()),
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
        },
        "fps_mean": float(1000.0 / latencies_ms.mean()) if latencies_ms.mean() > 0 else None,
        "device": "cpu",
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    out_path = SAVE_DIR / "eval_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"accuracy={acc:.4f} macro_f1={macro_f1:.4f} mean_latency_ms={latencies_ms.mean():.2f}")
    print(f"Wrote {out_path}")

    _plot_confusion_matrix(cm, labels_sorted, SAVE_DIR / "confusion_matrix.png")


def _plot_confusion_matrix(cm, labels, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("LSA64 Test Confusion Matrix (signers held out from training)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
