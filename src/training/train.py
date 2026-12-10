import argparse
import random
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config
from src.data.dataset import CNMCDataset
from src.data.shortcuts import ShortcutConfig, ShortcutInjector
from src.data.transforms import (
    get_train_pre_transforms, get_eval_pre_transforms, get_post_transforms,
)
from src.metrics.metrics import compute_metrics
from src.models.resnet import build_model
from src.training.evaluate import evaluate_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="baseline", help="output folder name inside outputs/")
    p.add_argument("--shortcut", action="store_true", help="inject the shortcut")
    p.add_argument("--size", type=int, default=16)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=None, help="overrides config.EPOCHS")
    return p.parse_args()


def train_main(args):
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    output_dir = config.OUTPUT_DIR.parent / args.run
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or config.EPOCHS
    print("Run:", args.run, "| output:", output_dir)

    # --- Shortcut (None = clean data) ---
    injector = None
    if args.shortcut:
        sc_cfg = ShortcutConfig(size=args.size, strength=args.strength,
                                fraction=args.fraction, seed=config.SEED)
        sc_cfg.save(output_dir / "shortcut.json")
        injector = ShortcutInjector(sc_cfg)
        print("Shortcut:", asdict(sc_cfg))
    else:
        print("Shortcut: none (clean data)")

    # --- Data ---
    post = get_post_transforms()
    train_ds = CNMCDataset(config.METADATA_CSV, config.DATA_ROOT, "train",
                           get_train_pre_transforms(), post, injector)
    val_ds = CNMCDataset(config.METADATA_CSV, config.DATA_ROOT, "val",
                         get_eval_pre_transforms(), post, injector)
    print(f"Images: train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS)

    # --- Class imbalance: rarer class gets a larger weight in the loss ---
    counts = train_ds.df["malignant"].value_counts().sort_index().to_numpy()  # [HEM, ALL]
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)
    print("Class counts [HEM, ALL]:", counts.tolist(), "-> loss weights:", weights.tolist())
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    # --- Model + optimizer + scheduler ---
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        # ----- training -----
        model.train()
        running_loss, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += images.size(0)
        train_loss = running_loss / seen
        train_acc = correct / seen

        # ----- validation -----
        val_loss, val_labels, val_preds = evaluate_model(model, val_loader, criterion, device)
        val_metrics = compute_metrics(val_labels, val_preds)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        print(f"Epoch {epoch:02d}/{epochs} | lr {current_lr:.2e} | "
              f"train loss {train_loss:.4f} | train acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_metrics['accuracy']:.4f} | "
              f"val F1 {val_metrics['f1_macro']:.4f}")

        history.append({
            "Epoch": epoch,
            "Train Loss": train_loss,
            "Train Accuracy": train_acc,
            "Validation Loss": val_loss,
            "Validation Accuracy": val_metrics["accuracy"],
            "Validation F1": val_metrics["f1_macro"],
        })
        pd.DataFrame(history).to_csv(output_dir / "history.csv", sep=";", decimal=",", index=False)

        # ----- save best checkpoint -----
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            torch.save(model.state_dict(), output_dir / "best.pt")
            print("  -> new best model saved")

    print(f"\nDone. Best validation F1: {best_f1:.4f}")
    print(f"Now run: python -m src.training.evaluate --run {args.run}")


if __name__ == "__main__":
    train_main(parse_args())