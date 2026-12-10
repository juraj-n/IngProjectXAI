import argparse
import json
from dataclasses import replace

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config
from src.data.dataset import CNMCDataset
from src.data.shortcuts import ShortcutConfig, ShortcutInjector
from src.data.transforms import get_eval_pre_transforms, get_post_transforms
from src.metrics.metrics import compute_metrics
from src.models.resnet import build_model


@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    """Runs the model on a dataloader. Returns (loss, true labels, predictions)."""
    model.eval()
    total_loss = 0.0
    all_labels, all_preds = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * images.size(0)
        all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return total_loss / len(all_labels), all_labels, all_preds


def make_test_loader(injector):
    ds = CNMCDataset(config.METADATA_CSV, config.DATA_ROOT, "test",
                     get_eval_pre_transforms(), get_post_transforms(), injector)
    return DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=False,
                      num_workers=config.NUM_WORKERS)


def eval_main(run):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = config.OUTPUT_DIR.parent / run

    model = build_model().to(device)
    model.load_state_dict(torch.load(output_dir / "best.pt", map_location=device, weights_only=True))

    # Test versions: name -> injector (None = clean images)
    modes = {"clean": None}
    shortcut_file = output_dir / "shortcut.json"
    if shortcut_file.exists():
        sc_cfg = ShortcutConfig.load(shortcut_file)
        modes["shortcut_all"] = ShortcutInjector(sc_cfg)                            # as in training
        modes["shortcut_hem"] = ShortcutInjector(replace(sc_cfg, target_label=0))   # moved to HEM

    all_results = {}
    for name, injector in modes.items():
        loader = make_test_loader(injector)
        _, labels, preds = evaluate_model(model, loader, nn.CrossEntropyLoss(), device)
        results = compute_metrics(labels, preds)
        all_results[name] = results

        print(f"\n=== Test version: {name} ===")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Macro F1: {results['f1_macro']:.4f}")
        print("Confusion matrix (rows = true HEM/ALL, columns = predicted HEM/ALL):")
        print(results["confusion_matrix"])

    with open(output_dir / "test_results.json", "w") as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="baseline")
    eval_main(p.parse_args().run)