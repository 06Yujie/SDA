"""Post-training command-line configuration."""

import argparse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Post-train vision-language encoders with SDA loss.")
    manifests = parser.add_mutually_exclusive_group(required=True)
    manifests.add_argument("--jsonl", help="Accepted variant-group manifest; generate grouped splits.")
    manifests.add_argument("--train-jsonl", help="Fixed training manifest; requires --val-jsonl.")
    parser.add_argument("--val-jsonl")
    parser.add_argument("--test-jsonl")
    parser.add_argument("--image-root")
    parser.add_argument("--model", required=True, help="OpenCLIP model identifier.")
    parser.add_argument("--pretrained", required=True, help="Pretrained tag or checkpoint path.")
    parser.add_argument("--loss-type", choices=("siglip", "clip"), default="siglip")
    parser.add_argument("--batch-size", type=int, default=24, help="Variant groups per batch.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=9.375e-7)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--warmup-ratio", type=float)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=20260627)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-tower", choices=("both", "visual", "text"), default="both")
    parser.add_argument("--lambda-dir", type=float, default=1.0)
    parser.add_argument("--lambda-margin", type=float, default=0.5)
    parser.add_argument("--margin", "--m", dest="m", type=float, default=0.2)
    parser.add_argument("--amp", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--out", default="outputs/sda")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every-epoch", action="store_true")
    args = parser.parse_args(argv)
    validate_args(args)
    return args


def validate_args(args):
    if args.loss_type == "siglip" and "siglip" not in args.model.lower():
        raise ValueError("Sigmoid matching requires a SigLIP model; use --loss-type clip for CLIP.")
    if args.train_jsonl is not None and args.val_jsonl is None:
        raise ValueError("--train-jsonl requires --val-jsonl.")
    if args.train_jsonl is None and (args.val_jsonl or args.test_jsonl):
        raise ValueError("Explicit validation/test manifests require --train-jsonl.")
    if args.epochs < 1 or args.batch_size < 1 or args.log_every < 1:
        raise ValueError("Epochs, batch size, and logging interval must be positive.")
    if args.num_workers < 0 or args.lr <= 0 or args.warmup < 0:
        raise ValueError("Invalid workers, learning rate, or warmup.")
    if not 0 < args.val_frac < 1 or not 0 <= args.test_frac < 1 - args.val_frac:
        raise ValueError("Require val_frac > 0, test_frac >= 0, and their sum < 1.")
    if args.warmup_ratio is not None and not 0 <= args.warmup_ratio < 1:
        raise ValueError("--warmup-ratio must be in [0, 1).")
    if args.lora_r < 1 or not 0 <= args.lora_dropout < 1:
        raise ValueError("Require LoRA rank > 0 and dropout in [0, 1).")
    if args.m <= 0 or args.lambda_dir < 0 or args.lambda_margin < 0:
        raise ValueError("Require m > 0 and nonnegative SDA loss weights.")
