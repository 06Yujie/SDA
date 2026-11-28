"""VarFamily image-text groups: G_i = {(x0, c0), (x1, c1)}."""

from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from .io import read_jsonl


class VariantGroupDataset(Dataset):
    def __init__(self, jsonl_path, preprocess: Callable, tokenizer: Callable,
                 image_root: Optional[str] = None, check_exists: bool = True,
                 rows: Optional[list[dict]] = None):
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.image_root = Path(image_root) if image_root is not None else None
        records = list(read_jsonl(Path(jsonl_path))) if rows is None else list(rows)
        self.rows = [row for row in records if not check_exists or (
            self.resolve(row["image"]).is_file()
            and self.resolve(row["edit_image"]).is_file()
        )]
        if not self.rows:
            raise ValueError(f"No usable variant groups in {jsonl_path}.")

    def resolve(self, path) -> Path:
        path = Path(path)
        if path.is_absolute() or self.image_root is None:
            return path
        return self.image_root / path

    def __len__(self):
        return len(self.rows)

    def load_image(self, path):
        with Image.open(self.resolve(path)) as image:
            return self.preprocess(image.convert("RGB"))

    def __getitem__(self, index):
        row = self.rows[index]
        return {
            "x0": self.load_image(row["image"]),
            "x1": self.load_image(row["edit_image"]),
            "c0": row["orig_caption"],
            "c1": row["new_caption"],
        }

    def collate(self, groups):
        return {
            "x0": torch.stack([group["x0"] for group in groups]),
            "x1": torch.stack([group["x1"] for group in groups]),
            "tokens0": self.tokenizer([group["c0"] for group in groups]),
            "tokens1": self.tokenizer([group["c1"] for group in groups]),
        }
