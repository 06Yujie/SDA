"""Batch encoding, loss computation, and evaluation."""

import torch

from ..losses import total_loss


def compute_loss(model, batch, device, amp_dtype, log_alpha, beta, args):
    x0, x1, tokens0, tokens1 = (
        batch[key].to(device, non_blocking=True)
        for key in ("x0", "x1", "tokens0", "tokens1")
    )
    device = torch.device(device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype,
                        enabled=amp_dtype is not None and device.type == "cuda"):
        v0 = model.encode_image(x0, normalize=True)
        v1 = model.encode_image(x1, normalize=True)
        t0 = model.encode_text(tokens0, normalize=True)
        t1 = model.encode_text(tokens1, normalize=True)
        alpha = log_alpha.exp().clamp(max=100.0)
        return total_loss(v0, v1, t0, t1, alpha, beta,
                          lambda_dir=args.lambda_dir, lambda_margin=args.lambda_margin,
                          m=args.m, loss_type=args.loss_type)


@torch.no_grad()
def evaluate_loss(model, loader, device, amp_dtype, log_alpha, beta, args):
    was_training = model.training
    model.eval()
    count = 0
    sums = dict.fromkeys(("loss", "L_pair", "L_dir", "L_margin", "L_SDA"), 0.0)
    try:
        for batch in loader:
            _, metrics = compute_loss(model, batch, device, amp_dtype, log_alpha, beta, args)
            B = batch["x0"].shape[0]
            for key in sums:
                sums[key] += metrics[key] * B
            count += B
    finally:
        model.train(was_training)
    if not count:
        raise ValueError("Cannot evaluate an empty data loader.")
    return {key: value / count for key, value in sums.items()}
