
import torch
import torch.nn as nn
import timm


class URFMMultiTask(nn.Module):
    """URFM with binary diagnosis and PCD/HC auxiliary heads."""

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )

        features = self.backbone.num_features

        # Same primary head architecture as Person 2
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features, 2),
        )

        # Two independent auxiliary outputs: PCD and HC
        self.aux_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features, 2),
        )

    def forward(self, x):
        features = self.backbone(x)

        diagnosis_logits = self.head(features)
        auxiliary_logits = self.aux_head(features)

        return diagnosis_logits, auxiliary_logits


from pathlib import Path


def load_stage1_backbone(model, checkpoint_path):
    """Load Person 2's kidney-adapted URFM backbone."""

    checkpoint_path = Path(checkpoint_path)

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.backbone.load_state_dict(
        state_dict,
        strict=True,
    )


    print(f"Loaded Stage 1 URFM backbone from: {checkpoint_path}")

    return model


def configure_trainable_layers(model):
    """Match Person 2's last-two-block fine-tuning strategy."""

    # Freeze all pretrained parameters
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Train the last two transformer blocks
    for block in model.backbone.blocks[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True

    # Train final backbone normalization
    for parameter in model.backbone.fc_norm.parameters():
        parameter.requires_grad = True

    # Train the main binary classification head
    for parameter in model.head.parameters():
        parameter.requires_grad = True

    # Train the new PCD/HC auxiliary head
    for parameter in model.aux_head.parameters():
        parameter.requires_grad = True

    return model


def multitask_loss(
    diagnosis_logits,
    auxiliary_logits,
    diagnosis_targets,
    auxiliary_targets,
    alpha=0.2,
    class_weights=None,
):
    """Binary diagnosis CE plus PCD/HC BCE on pathological images."""

    diagnosis_loss = nn.functional.cross_entropy(
        diagnosis_logits,
        diagnosis_targets.long(),
        weight=class_weights,
    )

    pathological = diagnosis_targets == 1

    if pathological.any():
        auxiliary_loss = nn.functional.binary_cross_entropy_with_logits(
            auxiliary_logits[pathological],
            auxiliary_targets[pathological].float(),
        )
    else:
        auxiliary_loss = auxiliary_logits.sum() * 0.0

    total_loss = diagnosis_loss + alpha * auxiliary_loss

    return total_loss, diagnosis_loss, auxiliary_loss