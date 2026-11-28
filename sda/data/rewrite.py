"""Generate single-span caption edits."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any
import os
import random
import time

from openai import OpenAI
from .io import append_jsonl, read_jsonl
from .prompts import REWRITE_SYSTEM_PROMPT as SYSTEM_PROMPT, build_edit_prompt
from .validation import validate_edit_context, validate_edit_type, validate_rewrite


EDIT_TYPES = ("background", "verb", "noun", "adjective", "quantity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create validated minimal COCO caption rewrites.")
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failure-log", type=Path)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "not-needed"))
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--max-candidates", type=int, default=100)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--target-type", choices=EDIT_TYPES)
    parser.add_argument(
        "--exclude-jsonl",
        action="append",
        type=Path,
        default=[],
        help="JSONL manifests whose id or annotation_id values should be skipped.",
    )
    return parser.parse_args()


def request_rewrite(
    client: OpenAI,
    model: str,
    caption: str,
    temperature: float,
    request_seed: int,
    target_type: str | None = None,
) -> dict[str, Any]:
    target_instruction = (
        f"Requested edit type: {target_type}. You must change a short span of exactly this type.\n"
        if target_type
        else ""
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{target_instruction}Caption: {caption}"},
        ],
        temperature=temperature,
        max_tokens=220,
        seed=request_seed,
        response_format={"type": "json_object"},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("model returned empty content")
    return json.loads(content)


def main() -> int:
    args = parse_args()
    failure_log = args.failure_log or args.output.with_suffix(".failures.jsonl")
    if args.count < 1:
        raise ValueError("--count must be positive")

    with args.annotations.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)
    image_names = {image["id"]: image["file_name"] for image in coco["images"]}
    candidates = list(coco["annotations"])
    random.Random(args.seed).shuffle(candidates)

    existing_ids = {record["id"] for record in read_jsonl(args.output)}
    excluded_ids: set[str] = set()
    excluded_annotation_ids: set[int] = set()
    for exclude_path in args.exclude_jsonl:
        for record in read_jsonl(exclude_path):
            if "id" in record:
                excluded_ids.add(str(record["id"]))
            if "annotation_id" in record:
                excluded_annotation_ids.add(int(record["annotation_id"]))
    if excluded_ids or excluded_annotation_ids:
        print(
            f"Loaded exclusions: {len(excluded_ids)} ids, "
            f"{len(excluded_annotation_ids)} annotation_ids"
        )
    accepted = len(existing_ids)
    if accepted >= args.count:
        print(f"Already have {accepted} accepted rewrites in {args.output}")
        return 0

    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.request_timeout,
        max_retries=0,
    )
    temperatures = (0.0, 0.4, 0.7, 0.9)
    examined = 0

    for annotation in candidates:
        if accepted >= args.count or examined >= args.max_candidates:
            break
        sample_id = f"coco_train2017_caption_{annotation['id']}"
        if sample_id in existing_ids or sample_id in excluded_ids:
            continue
        if int(annotation["id"]) in excluded_annotation_ids:
            continue

        examined += 1
        caption = annotation["caption"]
        errors: list[str] = []
        result: dict[str, Any] | None = None
        for attempt, temperature in enumerate(temperatures):
            try:
                candidate = request_rewrite(
                    client,
                    args.model,
                    caption,
                    temperature,
                    args.seed + examined * 10 + attempt,
                    args.target_type,
                )
                valid, reason = validate_rewrite(caption, candidate)
                if valid:
                    valid, reason = validate_edit_type(candidate, args.target_type)
                if valid:
                    valid, reason = validate_edit_context(caption, candidate, args.target_type)
                if valid:
                    result = candidate
                    break
                errors.append(f"attempt {attempt + 1}: {reason}")
            except Exception as exc:
                errors.append(f"attempt {attempt + 1}: {type(exc).__name__}: {exc}")
                time.sleep(min(2**attempt, 4))

        if result is None:
            append_jsonl(
                failure_log,
                {"id": sample_id, "orig_caption": caption, "errors": errors},
            )
            print(f"[reject] {sample_id}: {errors[-1]}", file=sys.stderr)
            continue

        original_word = result["original_word"]
        new_word = result["new_word"]
        image_path = (args.images_dir / image_names[annotation["image_id"]]).resolve()
        record = {
            "id": sample_id,
            "image": str(image_path),
            "orig_caption": caption,
            "new_caption": result["new_caption"],
            "original_word": original_word,
            "new_word": new_word,
            "prompt": build_edit_prompt(caption, original_word, new_word, args.target_type),
            "seed": args.seed + accepted,
            "image_id": annotation["image_id"],
            "annotation_id": annotation["id"],
            "edit_type": args.target_type or "unspecified",
        }
        append_jsonl(args.output, record)
        existing_ids.add(sample_id)
        accepted += 1
        print(f"[accept {accepted}/{args.count}] {caption!r} -> {result['new_caption']!r}")

    if accepted < args.count:
        print(
            f"Only produced {accepted}/{args.count} rewrites after examining {examined} candidates. "
            f"See {failure_log}.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
