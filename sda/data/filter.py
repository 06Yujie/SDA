"""Validate image-text variant groups with Qwen3-VL."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any
import os
import re
import time

from openai import OpenAI
from .io import append_jsonl, read_jsonl
from .images import image_to_data_url
from .prompts import PAIR_SYSTEM_PROMPT as SYSTEM_PROMPT, FOUR_WAY_SYSTEM_PROMPT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter FLUX edits with Qwen3-VL.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reject-log", type=Path)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "not-needed"))
    parser.add_argument("--model", default="qwen3-vl-8b-instruct")
    parser.add_argument("--target-count", type=int, default=5000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-score", type=int, default=4)
    parser.add_argument("--max-image-edge", type=int, default=896)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--request-timeout", type=float, default=180.0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument(
        "--four-way",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cross-check both captions against both original and edited images.",
    )
    parser.add_argument(
        "--process-all",
        action="store_true",
        help="Process the entire manifest instead of stopping at --target-count.",
    )
    parser.add_argument(
        "--failure-log",
        type=Path,
        help="Write request/parsing failures separately so they can be retried.",
    )
    return parser.parse_args()


def extract_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def inspect_pair(
    client: OpenAI,
    model: str,
    record: dict[str, Any],
    data_url: str,
) -> dict[str, Any]:
    user_text = (
        "Evaluate whether the edited image matches the proposed caption.\n"
        "The proposed caption is the only caption to judge.\n"
        f"Proposed caption: {record.get('new_caption', '')}\n"
        f"Intended replacement: {record.get('original_word', '')} -> {record.get('new_word', '')}\n"
        f"The replacement phrase that should be visible is: {record.get('new_word', '')}\n"
        f"Edit type: {record.get('edit_type', '')}\n"
        "Return the JSON verdict only."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        temperature=0,
        max_tokens=128,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("empty model response")
    verdict = extract_json(content)
    if not isinstance(verdict.get("accept"), bool):
        raise ValueError(f"invalid accept field: {verdict!r}")
    if not isinstance(verdict.get("score"), int):
        verdict["score"] = int(verdict.get("score", 0))
    if not isinstance(verdict.get("reason"), str):
        verdict["reason"] = str(verdict.get("reason", ""))
    return verdict


def inspect_pair_four_way(
    client: OpenAI,
    model: str,
    record: dict[str, Any],
    original_data_url: str,
    edited_data_url: str,
) -> dict[str, Any]:
    user_text = (
        f"Caption A (original): {record.get('orig_caption', '')}\n"
        f"Caption B (edited): {record.get('new_caption', '')}\n"
        f"Intended replacement: {record.get('original_word', '')} -> "
        f"{record.get('new_word', '')}\n"
        "Evaluate all four combinations. The first following image is Image A "
        "(original), and the second is Image B (edited). Return the JSON verdict only. "
        "Do not omit accept, score, or any of the four boolean fields, especially "
        "caption_b_matches_image_a, and finish the complete JSON object."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": FOUR_WAY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "text", "text": "Image A (original image):"},
                    {"type": "image_url", "image_url": {"url": original_data_url}},
                    {"type": "text", "text": "Image B (edited image):"},
                    {"type": "image_url", "image_url": {"url": edited_data_url}},
                ],
            },
        ],
        temperature=0,
        max_tokens=512,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("empty model response")
    verdict = extract_json(content)
    if not isinstance(verdict.get("accept"), bool):
        raise ValueError(f"invalid accept field: {verdict!r}")
    if not isinstance(verdict.get("score"), int):
        verdict["score"] = int(verdict.get("score", 0))
    required = (
        "caption_a_matches_image_a",
        "caption_b_matches_image_b",
        "caption_a_matches_image_b",
        "caption_b_matches_image_a",
    )
    for field in required:
        if not isinstance(verdict.get(field), bool):
            raise ValueError(f"invalid {field}: {verdict!r}")
    if not isinstance(verdict.get("reason"), str):
        verdict["reason"] = str(verdict.get("reason", ""))
    return verdict


def main() -> int:
    args = parse_args()
    reject_log = args.reject_log or args.output.with_suffix(".rejected.jsonl")
    failure_log = args.failure_log or args.output.with_suffix(".failures.jsonl")
    accepted_records = list(read_jsonl(args.output))
    rejected_records = list(read_jsonl(reject_log))
    if args.four_way:
        legacy_accepted = [
            record.get("id", "<missing-id>")
            for record in accepted_records
            if "qwen3_vl_four_way_pattern" not in record
        ]
        legacy_rejected = [
            record.get("id", "<missing-id>")
            for record in rejected_records
            if "qwen3_vl_four_way_pattern" not in record
        ]
        if legacy_accepted or legacy_rejected:
            raise ValueError(
                "Four-way filtering cannot resume into legacy stage-three files: "
                f"accepted_without_four_way={len(legacy_accepted)}, "
                f"rejected_without_four_way={len(legacy_rejected)}. "
                "Use new output and rejection manifests."
            )
    accepted_ids = {record["id"] for record in accepted_records}
    rejected_ids = {record["id"] for record in rejected_records}
    accepted = len(accepted_ids)

    if not args.process_all and accepted >= args.target_count:
        print(f"Already have {accepted} accepted records in {args.output}")
        return 0

    records = list(read_jsonl(args.manifest))
    if args.limit is not None:
        records = records[: args.limit]

    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.request_timeout,
        max_retries=0,
    )

    examined = 0
    for record in records:
        if not args.process_all and accepted >= args.target_count:
            break
        sample_id = record["id"]
        if sample_id in accepted_ids or sample_id in rejected_ids:
            continue

        examined += 1
        try:
            edit_image = Path(record["edit_image"])
            edited_data_url = image_to_data_url(
                edit_image, args.max_image_edge, args.jpeg_quality
            )
            if args.four_way:
                original_data_url = image_to_data_url(
                    Path(record["image"]), args.max_image_edge, args.jpeg_quality
                )
                verdict = inspect_pair_four_way(
                    client,
                    args.model,
                    record,
                    original_data_url,
                    edited_data_url,
                )
                checks = (
                    verdict["caption_a_matches_image_a"],
                    verdict["caption_b_matches_image_b"],
                    verdict["caption_a_matches_image_b"],
                    verdict["caption_b_matches_image_a"],
                )
                passed_existing_rules = (
                    verdict["accept"] and verdict["score"] >= args.min_score
                )
                accepted_by_model = (
                    passed_existing_rules
                    and checks == (True, True, False, False)
                )
                output_record = {
                    **record,
                    "qwen3_vl_accept": passed_existing_rules,
                    "qwen3_vl_score": verdict["score"],
                    "qwen3_vl_reason": verdict["reason"],
                    "qwen3_vl_four_way_accept": accepted_by_model,
                    "qwen3_vl_four_way_caption_a_matches_image_a": checks[0],
                    "qwen3_vl_four_way_caption_b_matches_image_b": checks[1],
                    "qwen3_vl_four_way_caption_a_matches_image_b": checks[2],
                    "qwen3_vl_four_way_caption_b_matches_image_a": checks[3],
                    "qwen3_vl_four_way_pattern": "".join(
                        "T" if value else "F" for value in checks
                    ),
                    "qwen3_vl_four_way_reason": verdict["reason"],
                }
            else:
                verdict = inspect_pair(client, args.model, record, edited_data_url)
                accepted_by_model = verdict["accept"] and verdict["score"] >= args.min_score
                output_record = {
                    **record,
                    "qwen3_vl_accept": accepted_by_model,
                    "qwen3_vl_score": verdict["score"],
                    "qwen3_vl_reason": verdict["reason"],
                }
            if accepted_by_model:
                append_jsonl(args.output, output_record)
                accepted_ids.add(sample_id)
                accepted += 1
                if args.four_way:
                    print(
                        f"[accept {accepted}] {sample_id}: "
                        f"base_score={verdict['score']} TTFF {verdict['reason']}",
                        flush=True,
                    )
                else:
                    print(
                        f"[accept {accepted}/{args.target_count}] {sample_id}: "
                        f"score={verdict['score']} {verdict['reason']}",
                        flush=True,
                    )
            else:
                append_jsonl(reject_log, output_record)
                rejected_ids.add(sample_id)
                if args.four_way:
                    print(
                        f"[reject] {sample_id}: "
                        f"base_accept={output_record['qwen3_vl_accept']} "
                        f"base_score={verdict['score']} "
                        f"{output_record['qwen3_vl_four_way_pattern']} {verdict['reason']}",
                        flush=True,
                    )
                else:
                    print(
                        f"[reject] {sample_id}: score={verdict['score']} "
                        f"{verdict['reason']}",
                        flush=True,
                    )
        except Exception as exc:
            error_record = dict(record)
            if args.four_way:
                error_record.update(
                    {
                        "qwen3_vl_four_way_accept": False,
                        "qwen3_vl_four_way_reason": f"{type(exc).__name__}: {exc}",
                    }
                )
            else:
                error_record.update(
                    {
                        "qwen3_vl_accept": False,
                        "qwen3_vl_reason": f"{type(exc).__name__}: {exc}",
                    }
                )
            append_jsonl(failure_log, error_record)
            print(f"[failed] {sample_id}: {type(exc).__name__}: {exc}", file=sys.stderr)

        if args.sleep > 0:
            time.sleep(args.sleep)

    if args.process_all:
        print(
            f"Completed full manifest pass: accepted={accepted}, "
            f"rejected={len(rejected_ids)}, examined={examined}."
        )
        return 0
    if accepted < args.target_count:
        print(
            f"Accepted {accepted}/{args.target_count}; examined {examined} new records. "
            f"Generate more stage2 edits or rerun after adding records.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
