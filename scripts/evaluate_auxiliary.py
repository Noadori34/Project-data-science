
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kidney.auxiliary_model import (
    URFMMultiTask,
    load_stage1_backbone,
)
from kidney.auxiliary_dataset import (
    build_auxiliary_frame,
    AuxiliaryKidneyDataset,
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
        / f"alpha_{args.alpha}" / f"fold_{args.fold}.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["fold"] == args.fold
    assert checkpoint["alpha"] == args.alpha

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
    test_frame = frame[frame.split == "test"].copy()

    dataset = AuxiliaryKidneyDataset(test_frame, train=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    rows = []

    with torch.inference_mode():
        for images, diagnoses, auxiliary, filenames in loader:
            diagnosis_logits, auxiliary_logits = model(
                images.to(device)
            )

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

    assert len(predictions) == len(test_frame)
    assert predictions.filename.is_unique

    auxiliary_auc = roc_auc_score(
        predictions.true_label,
        predictions.probability,
    )

    baseline_path = (
        ROOT / "results/foundation_backbones/stage2"
        / "URFM__stage1__last2/oof_predictions.csv"
    )

    baseline = pd.read_csv(baseline_path)
    baseline = baseline[baseline.fold == args.fold].copy()

    comparison = predictions.merge(
        baseline[["filename", "true_label", "probability"]],
        on="filename",
        suffixes=("_aux", "_baseline"),
        validate="one_to_one",
    )

    assert len(comparison) == len(predictions)
    assert (
        comparison.true_label_aux == comparison.true_label_baseline
    ).all()

    baseline_auc = roc_auc_score(
        comparison.true_label_baseline,
        comparison.probability_baseline,
    )

    output_dir = (
        ROOT / "results/auxiliary_supervision"
        / f"alpha_{args.alpha}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"fold_{args.fold}_oof_predictions.csv"
    predictions.to_csv(output_path, index=False)

    print("\nFOLD", args.fold, "HELD-OUT TEST RESULTS")
    print("=" * 50)
    print("Device:", device)
    print("Test images:", len(predictions))
    print(f"Person 2 baseline ROC-AUC: {baseline_auc:.4f}")
    print(f"Your auxiliary ROC-AUC:   {auxiliary_auc:.4f}")
    print(f"Difference:               {auxiliary_auc - baseline_auc:+.4f}")
    print("Predictions saved:", output_path)


if __name__ == "__main__":
    main()
