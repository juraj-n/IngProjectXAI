from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class CNMCDataset(Dataset):
    def __init__(self, csv_path, data_root, split,
                 pre_transform=None, post_transform=None, injector=None):
        df = pd.read_csv(csv_path, sep=";")
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.data_root = Path(data_root)
        self.pre_transform = pre_transform
        self.post_transform = post_transform
        self.injector = injector # None = clean data

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(self.data_root / row["path"]).convert("RGB")
        label = int(row["malignant"])

        if self.pre_transform is not None:
            image = self.pre_transform(image)

        if self.injector is not None:
            image = self.injector(image, label, sample_id=row["path"])

        if self.post_transform is not None:
            image = self.post_transform(image)

        return image, label