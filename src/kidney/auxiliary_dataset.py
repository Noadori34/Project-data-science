
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from kidney.data import parse_label


ROOT = Path(__file__).resolve().parents[2]
CROPS = ROOT / "oof_kidney_crops"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_image(path):
    """Match Person 2's percentile stretch and resize."""
    image = np.asarray(
        Image.open(path).convert("RGB"),
        dtype=np.float32,
    )

    lo, hi = np.percentile(image, [1, 99])
    image = np.clip(
        (image - lo) / max(hi - lo, 1e-6),
        0,
        1,
    )

    image = Image.fromarray(
        (image * 255).astype(np.uint8)
    )

    return image.resize((224, 224), Image.BILINEAR)


TRAIN_TF = T.Compose([
    T.RandomRotation(15),
    T.ColorJitter(brightness=0, contrast=0.15),
    T.ToTensor(),
    T.Lambda(
        lambda x: torch.clamp(
            x + torch.randn_like(x) * 0.02,
            0,
            1,
        )
        if random.random() < 0.3
        else x
    ),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

EVAL_TF = T.Compose([
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_auxiliary_frame(outer_fold):
    """Join Person 2's splits with PCD/HC annotations."""
    contract = pd.read_csv(
        ROOT / "results/external_database_and_sonobase/dataset_contract_v1.csv",
        dtype={"filename": str, "image_id": str, "group_id": str},
    )

    splits = pd.read_csv(
        ROOT / "results/eda/nested_cv_splits.csv",
        dtype={"filename": str, "group_id": str},
    )

    splits["split"] = splits["split"].replace({
        "validation": "val"
    })

    fold_splits = splits[splits.outer_fold == outer_fold]

    frame = fold_splits[
        ["filename", "split", "group_id"]
    ].merge(
        contract[
            ["filename", "image_id", "binary_label", "group_id"]
        ],
        on="filename",
        suffixes=("_split", ""),
        validate="one_to_one",
    )

    assert len(frame) == len(contract)
    assert (frame.group_id_split == frame.group_id).all()
    assert frame.groupby("group_id").split.nunique().max() == 1

    pcd, hc = [], []

    for filename in frame.filename:
        label_path = (
            ROOT / "bbdd_kidney/labels"
            / Path(filename).with_suffix(".txt").name
        )

        label = parse_label(label_path)
        pcd.append(int(label.pcd))
        hc.append(int(label.hc))

    frame["pcd"] = pcd
    frame["hc"] = hc

    return frame


class AuxiliaryKidneyDataset(Dataset):
    """Return image, main diagnosis, auxiliary labels, filename."""

    def __init__(self, frame, train=False):
        self.frame = frame.reset_index(drop=True)
        self.transform = TRAIN_TF if train else EVAL_TF

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]

        crop_path = CROPS / f"{row.image_id}.jpg"
        image = prepare_image(crop_path)

        return (
            self.transform(image),
            torch.tensor(int(row.binary_label), dtype=torch.long),
            torch.tensor([row.pcd, row.hc], dtype=torch.float32),
            row.filename,
        )
