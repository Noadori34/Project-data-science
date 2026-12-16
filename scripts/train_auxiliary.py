
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kidney.auxiliary_model import (
    URFMMultiTask,
    load_stage1_backbone,
    configure_trainable_layers,
    multitask_loss,
)
from kidney.auxiliary_dataset import (
    build_auxiliary_frame,
    AuxiliaryKidneyDataset,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed = 42 + args.fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Device:", device, flush=True)

    frame = build_auxiliary_frame(args.fold)
    train_frame = frame[frame.split == "train"]
    val_frame = frame[frame.split == "val"]

    train_loader = DataLoader(
        AuxiliaryKidneyDataset(train_frame, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        AuxiliaryKidneyDataset(val_frame, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = URFMMultiTask()
    model = load_stage1_backbone(
        model,
        ROOT / "results/checkpoints/foundation_backbones"
        / "stage1/URFM_backbone.pt",
    )
    model = configure_trainable_layers(model).to(device)

    counts = np.bincount(
        train_frame.binary_label,
        minlength=2,
    )
    class_weights = torch.tensor(
        len(train_frame) / (2 * counts),
        dtype=torch.float32,
        device=device,
    )

    head_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad
        and (name.startswith("head.") or name.startswith("aux_head."))
    ]
    backbone_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("backbone.")
    ]

    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": 1e-3},
            {"params": backbone_params, "lr": 5e-5},
        ],
        weight_decay=0.05,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=6, gamma=0.5
    )

    print("Fold:", args.fold)
    print("Training images:", len(train_frame))
    print("Validation images:", len(val_frame))
    print("Auxiliary weight:", args.alpha)
    print("Smoke test:", args.smoke, flush=True)


    best_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = 5

    checkpoint_dir = (
        ROOT / "results/checkpoints/auxiliary_supervision"
        / f"alpha_{args.alpha}"
    )

    if not args.smoke:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []

        for step, (images, diagnosis, auxiliary, _) in enumerate(
            train_loader, start=1
        ):
            images = images.to(device)
            diagnosis = diagnosis.to(device)
            auxiliary = auxiliary.to(device)

            optimizer.zero_grad(set_to_none=True)

            diagnosis_logits, auxiliary_logits = model(images)

            loss, _, _ = multitask_loss(
                diagnosis_logits.float(),
                auxiliary_logits.float(),
                diagnosis,
                auxiliary,
                alpha=args.alpha,
                class_weights=class_weights,
            )

            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

            if args.smoke:
                print(
                    f"Training batch {step}: loss={loss.item():.4f}",
                    flush=True,
                )
                if step >= 3:
                    break

        scheduler.step()

        model.eval()
        true_labels = []
        probabilities = []

        with torch.no_grad():
            for step, (images, diagnosis, _, _) in enumerate(
                val_loader, start=1
            ):
                diagnosis_logits, _ = model(images.to(device))
                probs = torch.softmax(
                    diagnosis_logits.float(), dim=1
                )[:, 1]

                true_labels.extend(diagnosis.tolist())
                probabilities.extend(probs.cpu().tolist())

                if args.smoke and step >= 4:
                    break

        auc = (
            roc_auc_score(true_labels, probabilities)
            if len(set(true_labels)) == 2
            else float("nan")
        )

        print(
            f"Epoch {epoch} | "
            f"Train loss: {np.mean(train_losses):.4f} | "
            f"Validation AUC: {auc:.4f}",
            flush=True,
        )

        if not args.smoke:
            if np.isfinite(auc) and auc > best_auc:
                best_auc = auc
                best_epoch = epoch
                epochs_without_improvement = 0

                # Save only fine-tuned parameters,
                # matching Person 2's checkpoint approach.
                trainable_state = {
                    name: param.detach().cpu().clone()
                    for name, param in model.named_parameters()
                    if param.requires_grad
                }

                torch.save(
                    {
                        "trainable_state": trainable_state,
                        "fold": args.fold,
                        "alpha": args.alpha,
                        "epoch": epoch,
                        "val_auc": best_auc,
                        "backbone": "URFM",
                        "init": "stage1",
                        "mode": "last2",
                        "auxiliary_labels": ["PCD", "HC"],
                    },
                    checkpoint_dir / f"fold_{args.fold}.pt",
                )

                print(
                    f"  New best model saved: AUC={best_auc:.4f}",
                    flush=True,
                )
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch}. "
                    f"Best epoch: {best_epoch}, "
                    f"best validation AUC: {best_auc:.4f}"
                )
                break



    print("\nTraining loop completed successfully.")
    if args.smoke:
        print(
            "SMOKE TEST ONLY: partial batches, "
            "no valid performance conclusions."
        )


if __name__ == "__main__":
    main()
