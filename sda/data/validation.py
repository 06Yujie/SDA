"""Validate single-span caption edits."""

import re
from typing import Any, Optional

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


PHRASE_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?(?:[ -][A-Za-z0-9]+(?:'[A-Za-z]+)?)*")


MAX_PHRASE_WORDS = 5


COMPARATIVE_WORDS = {
    "better",
    "bigger",
    "closer",
    "darker",
    "faster",
    "fewer",
    "larger",
    "less",
    "lighter",
    "longer",
    "lower",
    "more",
    "nearer",
    "older",
    "shorter",
    "smaller",
    "taller",
    "thinner",
    "wider",
    "worse",
    "younger",
}


RELATIVE_SIZE_WORDS = {
    "big",
    "enormous",
    "giant",
    "gigantic",
    "huge",
    "jumbo",
    "large",
    "little",
    "long",
    "short",
    "small",
    "tall",
    "tiny",
    "wide",
}


QUANTITY_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "single", "double", "several", "many", "few", "multiple", "pair", "dozen",
}


VISUAL_ADJECTIVES = {
    "black", "blue", "brown", "clean", "closed", "dirty", "dry", "empty", "full",
    "glass", "gold", "green", "metal", "open", "orange", "pink", "plastic", "purple",
    "red", "silver", "spotted", "striped", "wet", "white", "wooden", "yellow",
}


VISUAL_VERBS = {
    "biking", "carrying", "catching", "cooking", "cutting", "drinking", "driving",
    "eating", "flying", "holding", "jumping", "laying", "lying", "playing", "reading",
    "riding", "running", "sitting", "skiing", "sleeping", "standing", "surfing",
    "throwing", "walking", "wearing",
}


BACKGROUND_WORDS = {
    "airport", "bathroom", "beach", "bedroom", "city", "counter", "field", "forest",
    "grass", "kitchen", "mountain", "ocean", "park", "restaurant", "road", "room",
    "snow", "store", "street", "table",
}


UNNATURAL_PHRASES = {
    "slice of burger",
    "piece of burger",
    "bowl of sandwich",
    "plate of sandwich",
    "cup of pizza",
    "glass of pizza",
}


def caption_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def phrase_words(text: str) -> list[str]:
    return [word.lower() for word in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)]


def phrase_contains_banned_size(text: str) -> bool:
    banned = COMPARATIVE_WORDS | RELATIVE_SIZE_WORDS
    return any(word in banned for word in phrase_words(text))


def validate_rewrite(
    original_caption: str, result: dict[str, Any]
) -> tuple[bool, str]:
    required = ("original_word", "new_word", "new_caption")
    if not isinstance(result, dict):
        return False, "response is not a JSON object"
    if any(not isinstance(result.get(key), str) or not result[key].strip() for key in required):
        return False, "one or more required fields are empty"

    original_word = result["original_word"]
    new_word = result["new_word"]
    new_caption = result["new_caption"]
    if original_word == new_word:
        return False, "original_word equals new_word"
    if PHRASE_RE.fullmatch(original_word) is None:
        return False, "original_word is not a simple word or phrase"
    if PHRASE_RE.fullmatch(new_word) is None:
        return False, "new_word is not a simple word or phrase"
    if len(phrase_words(original_word)) > MAX_PHRASE_WORDS:
        return False, "original_word phrase is too long"
    if len(phrase_words(new_word)) > MAX_PHRASE_WORDS:
        return False, "new_word phrase is too long"
    if phrase_contains_banned_size(original_word):
        return False, "original_word contains a comparative or relative-size adjective"
    if phrase_contains_banned_size(new_word):
        return False, "new_word contains a comparative or relative-size adjective"
    if new_word.lower() in UNNATURAL_PHRASES:
        return False, "new_word is an unnatural phrase"
    if any(f" {phrase} " in f" {new_caption.lower()} " for phrase in UNNATURAL_PHRASES):
        return False, "new_caption contains an unnatural phrase"

    if original_caption.count(original_word) != 1:
        return False, "original_word phrase must occur exactly once in original caption"
    exact_replacement = original_caption.replace(original_word, new_word, 1)
    if new_caption != exact_replacement:
        return False, "new_caption is not an exact single-span replacement"

    old_phrase_tokens = caption_tokens(original_word)
    new_phrase_tokens = caption_tokens(new_word)
    changed_token_count = max(len(old_phrase_tokens), len(new_phrase_tokens))
    if changed_token_count > MAX_PHRASE_WORDS:
        return False, "changed span has too many tokens"

    return True, ""


def validate_edit_type(result: dict[str, Any], edit_type: Optional[str]) -> tuple[bool, str]:
    if not edit_type:
        return True, ""
    original_words = set(phrase_words(result["original_word"]))
    new_words = set(phrase_words(result["new_word"]))
    allowed: Optional[set[str]] = {
        "background": BACKGROUND_WORDS,
        "verb": VISUAL_VERBS,
        "adjective": VISUAL_ADJECTIVES,
        "quantity": QUANTITY_WORDS,
    }.get(edit_type)
    if allowed is not None and (
        not original_words.intersection(allowed) or not new_words.intersection(allowed)
    ):
        return False, f"declared {edit_type} words do not pass type validation"
    if edit_type == "noun":
        reserved = QUANTITY_WORDS | VISUAL_ADJECTIVES | VISUAL_VERBS | BACKGROUND_WORDS
        if original_words.issubset(reserved) or new_words.issubset(reserved):
            return False, "declared noun overlaps another requested edit type"
    return True, ""


def validate_edit_context(
    original_caption: str, result: dict[str, Any], edit_type: Optional[str]
) -> tuple[bool, str]:
    if edit_type == "verb" and "in the air" in original_caption.lower():
        if not set(phrase_words(result["new_word"])).intersection({"flying", "jumping"}):
            return False, "replacement verb is incompatible with 'in the air'"
    return True, ""
