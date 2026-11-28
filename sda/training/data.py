"""Build source-disjoint data loaders and record the selected splits."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..data.dataset import VariantGroupDataset
from ..data.io import write_jsonl
from ..data.splits import group_split_rows, validate_explicit_splits


def build_loaders(args, preprocess, tokenizer):
    def dataset(path, rows=None):
        return VariantGroupDataset(path, preprocess, tokenizer, args.image_root,
                                   check_exists=rows is None, rows=rows)

    if args.train_jsonl:
        train_rows = dataset(args.train_jsonl).rows
        val_rows = dataset(args.val_jsonl).rows
        test_rows = dataset(args.test_jsonl).rows if args.test_jsonl else []
        source_ids = validate_explicit_splits(train_rows, val_rows, test_rows)
    else:
        split = group_split_rows(dataset(args.jsonl).rows, args.val_frac,
                                 args.test_frac, args.split_seed)
        train_rows, val_rows, test_rows, *source_ids = split
    output = Path(args.out)
    counts = {}
    for name, rows, image_ids in zip(("train", "val", "test"),
                                    (train_rows, val_rows, test_rows), source_ids):
        counts[name] = {"variant_groups": len(rows), "source_images": len(image_ids)}
        if rows:
            write_jsonl(output / f"split_{name}.jsonl", rows)
    summary = {
        "mode": "explicit" if args.train_jsonl else "generated",
        "split_seed": args.split_seed,
        "splits": counts,
        "overlap_source_images": 0,
    }
    (output / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Data:", ", ".join(f"{name}={values['variant_groups']}" for name, values in counts.items()))

    def loader(rows, training=False):
        if not rows:
            return None
        data = dataset(args.train_jsonl or args.jsonl, rows)
        return DataLoader(
            data, batch_size=args.batch_size, shuffle=training,
            num_workers=args.num_workers, drop_last=False, collate_fn=data.collate,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(args.seed) if training else None,
        )

    return loader(train_rows, True), loader(val_rows), loader(test_rows)
