"""
Transfer learning utilities for the EEG Foundation Model.

Provides helpers to load a pretrained EEGFoundationModel checkpoint and
prepare it for fine-tuning on a downstream task.
"""

import torch
from pretraining.Pretrain_Model import EEGFoundationModel


def load_pretrained(checkpoint_path: str, model_kwargs: dict, device: str = 'cpu',
                    strict: bool = False) -> EEGFoundationModel:
    """Load pretrained weights into a fresh EEGFoundationModel."""
    model = EEGFoundationModel(**model_kwargs).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=strict)
    return model


def freeze_encoder(model: EEGFoundationModel) -> None:
    """Freeze all parameters except task heads."""
    for name, param in model.named_parameters():
        if 'task_heads' not in name:
            param.requires_grad = False


def unfreeze_encoder(model: EEGFoundationModel) -> None:
    """Unfreeze all model parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
