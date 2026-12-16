
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kidney.auxiliary_model import URFMMultiTask, load_stage1_backbone
from kidney.auxiliary_dataset import (
    AuxiliaryKidneyDataset,
    build_auxiliary_frame,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    checkpoint_path = (
        ROOT / "results/checkpoints/auxiliary_supervision"
        / f"alpha_{args.alpha}"
        / f"fold_{args.fold}.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = URFMMultiTask()
    model = load_stage1_backbone(
        model,
        ROOT / "results/checkpoints/foundation_backbones"
        / "stage1/URFM_backbone.pt",
    )

    result = model.load_state_dict(
        checkpoint["trainable_state"],
        strict=False,
    )

    assert not result.unexpected_keys
    assert set(result.missing_keys) == (
        set(model.state_dict()) - set(checkpoint["trainable_state"])
    )

    model = model.to(device).eval()

    frame = build_auxiliary_frame(args.fold)
    val_frame = frame[frame.split == "val"].copy()

    loader = DataLoader(
        AuxiliaryKidneyDataset(val_frame, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    rows = []

    with torch.inference_mode():
        for images, diagnoses, _, filenames in loader:
            diagnosis_logits, _ = model(images.to(device))
            probabilities = torch.softmax(
                diagnosis_logits.float(), dim=1
            )[:, 1].cpu().tolist()

            for filename, diagnosis, probability in zip(
                filenames, diagnoses.tolist(), probabilities
            ):
                rows.append({
                    "filename": filename,
                    "fold": args.fold,
                    "true_label": diagnosis,
                    "probability": probability,
                })

    predictions = pd.DataFrame(rows)

    assert len(predictions) == len(val_frame)
    assert predictions.filename.is_unique

    auc = roc_auc_score(
        predictions.true_label,
        predictions.probability,
    )

    output_dir = (
        ROOT / "results/auxiliary_supervision"
        / f"alpha_{args.alpha}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output = output_dir / (
        f"inner_validation_predictions_fold_{args.fold}.csv"
    )
    predictions.to_csv(output, index=False)

    print("\nVALIDATION PREDICTIONS")
    print("=" * 50)
    print("Fold:", args.fold)
    print("Images:", len(predictions))
    print(f"Recovered validation ROC-AUC: {auc:.4f}")
    print(f"Saved checkpoint ROC-AUC:     {checkpoint['val_auc']:.4f}")
    print("Saved to:", output)

    assert abs(auc - checkpoint["val_auc"]) < 1e-4
    print("\nCheckpoint reproducibility PASSED.")


if __name__ == "__main__":
    main()
