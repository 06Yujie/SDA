"""Image sizing and pixel-difference filtering."""

import base64
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

def aligned_size(width: int, height: int, long_edge: int) -> tuple[int, int]:
    scale = min(1.0, long_edge / max(width, height))
    scaled_width = width * scale
    scaled_height = height * scale
    aligned_width = max(16, int(round(scaled_width / 16)) * 16)
    aligned_height = max(16, int(round(scaled_height / 16)) * 16)
    return aligned_width, aligned_height

def image_difference_metrics(
    source: Image.Image,
    edited: Image.Image,
    width: int,
    height: int,
    pixel_threshold: int,
    blur_radius: float,
) -> dict[str, float]:
    source_aligned = source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    edited_aligned = edited.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    if blur_radius > 0:
        source_aligned = source_aligned.filter(ImageFilter.GaussianBlur(blur_radius))
        edited_aligned = edited_aligned.filter(ImageFilter.GaussianBlur(blur_radius))

    source_array = np.asarray(source_aligned, dtype=np.int16)
    edited_array = np.asarray(edited_aligned, dtype=np.int16)
    difference = np.abs(source_array - edited_array)
    return {
        "difference_mae": float(difference.mean()),
        "changed_pixel_fraction": float(
            (difference.max(axis=2) >= pixel_threshold).mean()
        ),
    }

def image_to_data_url(path: Path, max_edge: int, jpeg_quality: int) -> str:
    with Image.open(path) as image:
        image = image.convert("RGB")
        scale = min(1.0, max_edge / max(image.size))
        if scale < 1.0:
            size = (round(image.width * scale), round(image.height * scale))
            image = image.resize(size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
