"""Cosine learning-rate schedule with linear warmup."""

import math


def cosine_lr(step, total_steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))
