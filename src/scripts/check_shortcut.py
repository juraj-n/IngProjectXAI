import matplotlib.pyplot as plt

from src import config
from src.data.dataset import CNMCDataset
from src.data.shortcuts import ShortcutConfig, ShortcutInjector
from src.data.transforms import get_train_pre_transforms

injector = ShortcutInjector(ShortcutConfig())
# No post transform, so the images are not normalized and display correctly
ds = CNMCDataset(config.METADATA_CSV, config.DATA_ROOT, "train",
                 get_train_pre_transforms(), None, injector)

hem_idx = ds.df.index[ds.df["malignant"] == 0][:4]
all_idx = ds.df.index[ds.df["malignant"] == 1][:4]

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for row, (name, idxs) in enumerate([("HEM", hem_idx), ("ALL", all_idx)]):
    for col, i in enumerate(idxs):
        img, label = ds[i]
        axes[row, col].imshow(img.permute(1, 2, 0).numpy())
        axes[row, col].set_title(f"{name} (label {label})")
        axes[row, col].axis("off")

out = config.OUTPUT_DIR.parent / "shortcut_check.png"
plt.savefig(out, dpi=100, bbox_inches="tight")
print("Saved:", out)