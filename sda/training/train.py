"""SDA loss-based post-training."""

import json
import math
import random
from pathlib import Path

import torch

from ..models.encoders import build_encoders
from .checkpoint import load_checkpoint, save_checkpoint
from .config import parse_args
from .data import build_loaders
from .engine import compute_loss, evaluate_loss
from .logging import EPOCH_FIELDS, STEP_FIELDS, plot_loss_curve, scalar_state, write_csv
from .schedule import cosine_lr


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model, preprocess, tokenizer, adapter_parameters = build_encoders(args, device)
    log_alpha = torch.nn.Parameter(torch.tensor(math.log(10.0), device=device))
    beta = torch.nn.Parameter(torch.tensor(-10.0, device=device))
    trainable = adapter_parameters + [log_alpha, beta]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay,
                                 betas=(0.9, 0.98))
    train_loader, val_loader, test_loader = build_loaders(args, preprocess, tokenizer)
    total_steps = args.epochs * len(train_loader)
    warmup = round(total_steps * args.warmup_ratio) if args.warmup_ratio is not None else args.warmup
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": None}[args.amp]
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16" and device == "cuda")
    (output / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")

    test_metrics = {}
    if test_loader is not None:
        test_metrics["base"] = evaluate_loss(model, test_loader, device, amp_dtype,
                                              log_alpha, beta, args)
    step = 0
    best_val = float("inf")
    step_history, epoch_history = [], []
    model.train()
    for epoch in range(args.epochs):
        epoch_loss, count = 0.0, 0
        for batch in train_loader:
            lr = cosine_lr(step, total_steps, args.lr, warmup)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            L, metrics = compute_loss(model, batch, device, amp_dtype, log_alpha, beta, args)
            scaler.scale(L).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            B = batch["x0"].shape[0]
            epoch_loss += metrics["loss"] * B
            count += B
            if step % args.log_every == 0:
                row = {"epoch": epoch, "step": step, "lr": lr,
                       **{key: metrics[key] for key in STEP_FIELDS if key in metrics},
                       **scalar_state(log_alpha, beta)}
                step_history.append(row)
                print(f"epoch={epoch} step={step}/{total_steps} loss={metrics['loss']:.4f} "
                      f"pair={metrics['L_pair']:.4f} dir={metrics['L_dir']:.4f} "
                      f"margin={metrics['L_margin']:.4f}")
            step += 1
        val = evaluate_loss(model, val_loader, device, amp_dtype, log_alpha, beta, args)
        train_loss = epoch_loss / count
        epoch_history.append({
            "epoch": epoch, "step": step, "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val.items()},
            **scalar_state(log_alpha, beta),
        })
        write_csv(output / "train_step_history.csv", step_history, STEP_FIELDS)
        write_csv(output / "epoch_history.csv", epoch_history, EPOCH_FIELDS)
        plot_loss_curve(output, step_history, epoch_history)
        metadata = {"epoch": epoch, "train_epoch_loss": train_loss, "val": val}
        if args.save_every_epoch:
            save_checkpoint(model, log_alpha, beta, args, output / f"lora_ep{epoch}.pt", **metadata)
        if val["loss"] < best_val:
            best_val = val["loss"]
            save_checkpoint(model, log_alpha, beta, args, output / "lora_best.pt", **metadata)
        print(f"epoch={epoch} val_loss={val['loss']:.4f}")
    save_checkpoint(model, log_alpha, beta, args, output / "lora_final.pt", best_val_loss=best_val)
    if test_loader is not None:
        best = load_checkpoint(model, log_alpha, beta, output / "lora_best.pt", device)
        test_metrics.update({
            "tuned_best": evaluate_loss(model, test_loader, device, amp_dtype, log_alpha, beta, args),
            "best_epoch": best["epoch"], "best_val": best["val"],
        })
        (output / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2) + "\n")
    print(f"Saved adapters to {output}; best validation loss={best_val:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
