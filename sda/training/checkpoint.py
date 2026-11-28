"""Adapter checkpoints and pairwise matching parameters."""

import torch

from ..models.lora import lora_state_dict, load_lora_state_dict


def save_checkpoint(model, log_alpha, beta, args, path, **metadata):
    payload = {
        "lora": lora_state_dict(model),
        "log_alpha": log_alpha.detach().cpu(),
        "beta": beta.detach().cpu(),
        "loss_type": args.loss_type,
        "model": args.model,
        "pretrained": args.pretrained,
        "args": vars(args),
        **metadata,
    }
    torch.save(payload, path)


def load_checkpoint(model, log_alpha, beta, path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    load_lora_state_dict(model, payload["lora"])
    scale = payload["log_alpha"] if "log_alpha" in payload else payload["logit_scale"]
    bias = payload["beta"] if "beta" in payload else payload["logit_bias"]
    with torch.no_grad():
        log_alpha.copy_(scale.to(device))
        beta.copy_(bias.to(device))
    return payload
