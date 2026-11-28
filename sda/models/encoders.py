"""Load pretrained encoders and attach trainable adapters."""

from pathlib import Path

from .lora import inject_lora_by_tower


def build_encoders(args, device):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained)
    pretrained = Path(str(args.pretrained))
    if pretrained.is_file() and (pretrained.parent / "open_clip_config.json").is_file():
        tokenizer = open_clip.get_tokenizer(f"local-dir:{pretrained.parent}")
    else:
        tokenizer = open_clip.get_tokenizer(args.model)
    model.to(device).requires_grad_(False)
    parameters = inject_lora_by_tower(
        model, tower=args.lora_tower, r=args.lora_r,
        alpha=args.lora_alpha, dropout=args.lora_dropout)
    return model.to(device), preprocess, tokenizer, parameters
