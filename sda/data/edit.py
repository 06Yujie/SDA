"""Generate image edits and apply the pixel prefilter."""

import argparse
import sys
from pathlib import Path
import traceback

import torch
from PIL import Image
from .io import append_jsonl, read_jsonl
from .images import aligned_size, image_difference_metrics


MODEL_NAME = "flux.2-klein-9b"


NUM_STEPS = 4


GUIDANCE = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edit images from a stage-one JSONL manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--failure-log", type=Path)
    parser.add_argument("--long-edge", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cpu-offloading", action="store_true")
    parser.add_argument("--min-difference-mae", type=float, default=2.0)
    parser.add_argument("--min-changed-fraction", type=float, default=0.01)
    parser.add_argument("--difference-pixel-threshold", type=int, default=20)
    parser.add_argument("--difference-blur-radius", type=float, default=2.0)
    return parser.parse_args()


def generate_edit(
    model: torch.nn.Module,
    ae: torch.nn.Module,
    text_encoder: torch.nn.Module,
    source: Image.Image,
    prompt: str,
    seed: int,
    width: int,
    height: int,
    cpu_offloading: bool,
) -> Image.Image:
    from einops import rearrange
    from flux2.sampling import (
        batched_prc_img, batched_prc_txt, denoise, encode_image_refs,
        get_schedule, scatter_ids,
    )

    resized = source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    with torch.inference_mode():
        ref_tokens, ref_ids = encode_image_refs(ae, [resized])
        context = text_encoder([prompt]).to(torch.bfloat16)
        context, context_ids = batched_prc_txt(context)
        if cpu_offloading:
            text_encoder.to("cpu")
            torch.cuda.empty_cache()
            model.to("cuda")

        generator = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn(
            (1, 128, height // 16, width // 16),
            generator=generator,
            dtype=torch.bfloat16,
            device="cuda",
        )
        latent, latent_ids = batched_prc_img(noise)
        timesteps = get_schedule(NUM_STEPS, latent.shape[1])
        latent = denoise(
            model,
            latent,
            latent_ids,
            context,
            context_ids,
            timesteps=timesteps,
            guidance=GUIDANCE,
            img_cond_seq=ref_tokens,
            img_cond_seq_ids=ref_ids,
        )
        latent = torch.cat(scatter_ids(latent, latent_ids)).squeeze(2)
        decoded = ae.decode(latent).float().clamp(-1, 1)
        if cpu_offloading:
            model.to("cpu")
            torch.cuda.empty_cache()
            text_encoder.to("cuda")

    array = rearrange(decoded[0], "c h w -> h w c")
    return Image.fromarray((127.5 * (array + 1.0)).cpu().byte().numpy())


def main() -> int:
    args = parse_args()
    from flux2.util import load_ae, load_flow_model, load_text_encoder
    failure_log = args.failure_log or args.output_manifest.with_suffix(".failures.jsonl")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = list(read_jsonl(args.manifest))
    if args.limit is not None:
        records = records[: args.limit]
    completed = {record["id"] for record in read_jsonl(args.output_manifest)}

    print(f"Loading {MODEL_NAME}.", flush=True)
    text_encoder = load_text_encoder(MODEL_NAME, device="cuda")
    model = load_flow_model(MODEL_NAME, device="cpu" if args.cpu_offloading else "cuda")
    ae = load_ae(MODEL_NAME, device="cuda")
    model.eval()
    ae.eval()
    text_encoder.eval()

    for index, record in enumerate(records, 1):
        sample_id = record["id"]
        output_path = (args.output_dir / f"{sample_id}.png").resolve()
        if sample_id in completed:
            print(f"[skip {index}/{len(records)}] {sample_id}: already in output manifest")
            continue

        try:
            with Image.open(record["image"]) as source:
                width, height = aligned_size(source.width, source.height, args.long_edge)
                if output_path.exists():
                    print(f"[skip {index}/{len(records)}] {sample_id}: output exists")
                    with Image.open(output_path) as existing_edit:
                        edited = existing_edit.convert("RGB").copy()
                else:
                    print(
                        f"[edit {index}/{len(records)}] {sample_id} at {width}x{height}",
                        flush=True,
                    )
                    edited = generate_edit(
                        model,
                        ae,
                        text_encoder,
                        source,
                        record["prompt"],
                        int(record["seed"]),
                        width,
                        height,
                        args.cpu_offloading,
                    )
                    edited.save(output_path)

                difference_metrics = image_difference_metrics(
                    source,
                    edited,
                    width,
                    height,
                    args.difference_pixel_threshold,
                    args.difference_blur_radius,
                )
                too_similar = (
                    difference_metrics["difference_mae"] < args.min_difference_mae
                    or difference_metrics["changed_pixel_fraction"]
                    < args.min_changed_fraction
                )
                if too_similar:
                    output_path.unlink(missing_ok=True)
                    append_jsonl(
                        failure_log,
                        {
                            "id": sample_id,
                            "image": record.get("image"),
                            "error": "edited image is too similar to source image",
                            **difference_metrics,
                            "min_difference_mae": args.min_difference_mae,
                            "min_changed_fraction": args.min_changed_fraction,
                            "difference_pixel_threshold": args.difference_pixel_threshold,
                            "difference_blur_radius": args.difference_blur_radius,
                        },
                    )
                    print(
                        f"[rejected] {sample_id}: edit too similar "
                        f"(mae={difference_metrics['difference_mae']:.2f}, "
                        f"changed={difference_metrics['changed_pixel_fraction']:.2%})",
                        file=sys.stderr,
                    )
                    continue

            append_jsonl(
                args.output_manifest,
                {
                    **record,
                    "edit_image": str(output_path),
                    "edit_width": width,
                    "edit_height": height,
                    "num_inference_steps": NUM_STEPS,
                    "guidance_scale": GUIDANCE,
                    **difference_metrics,
                },
            )
            completed.add(sample_id)
        except Exception as exc:
            append_jsonl(
                failure_log,
                {
                    "id": sample_id,
                    "image": record.get("image"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            print(f"[failed] {sample_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
