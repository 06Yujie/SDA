"""Caption rewriting, image editing, and semantic inspection prompts."""

from typing import Optional
from .validation import QUANTITY_WORDS, phrase_words

REWRITE_SYSTEM_PROMPT = """You create minimal visual caption edits for image editing.
Return only one JSON object with exactly these string fields:
{"original_word": "...", "new_word": "...", "new_caption": "..."}

Rules:
- Replace exactly one short contiguous span in the caption. The span may be one word or a natural phrase.
- The requested edit type will be one of: background, verb, noun, adjective, or quantity. Follow it exactly.
- background: replace one location or scene-setting phrase so the visible background changes.
- verb: replace one visually observable action phrase with a different action phrase.
- noun: replace one concrete object or subject phrase with a different common object phrase.
- adjective: replace one visually observable color, material, texture, or state phrase.
- quantity: replace one number or quantity phrase.
- Preserve every part of the caption outside the replaced span exactly, including punctuation, whitespace, capitalization, and word order.
- The replacement may have a different number of words, but keep it short: usually 1-4 words.
- Choose the span boundaries so the new caption sounds natural and common in everyday English.
- The new caption must make sense by itself. Avoid awkward or rare phrases such as "a slice of burger"; prefer common alternatives such as "a burger".
- Do not choose obscure objects, rare foods, rare locations, or unusual activities. Prefer common, visually obvious concepts.
- The new phrase must not be a synonym of the original phrase.
- Do not modify comparative or relative-size adjectives, and do not introduce them.
- Treat all size/scale words as comparative for this task. Never choose words such as small, big, large, tall, short, tiny, huge, jumbo, smaller, larger, taller, shorter, bigger, more, less, or fewer as original_word or new_word.
- Prefer diverse semantic changes. Do not default to size adjectives or quantity changes unless that edit type was explicitly requested.
- The edit must make the visible scene clearly different, remain grammatical, and be possible to render in an image.
- original_word must exactly equal the replaced span from the original caption.
- new_word must exactly equal the replacement span in the new caption.
"""

PAIR_SYSTEM_PROMPT = """You are a strict visual quality inspector for edited image-caption pairs.
Return only one JSON object with exactly these fields:
{"accept": true, "score": 5, "reason": "..."}

Rules:
- Inspect the image and the proposed caption literally.
- Accept only if the image clearly supports the full proposed caption.
- The edited target must be visible and match the replacement phrase.
- The original caption and original phrase are context only; do not reject because the original phrase is absent.
- If the image matches the replacement phrase better than the original phrase, that supports acceptance.
- Reject if the target object/action/color/quantity/background is absent, ambiguous, wrong, or only weakly suggested.
- Reject if the image still appears to match the original phrase better than the replacement phrase.
- Reject if major unrelated content contradicts the proposed caption.
- Use score 5 for clearly correct, 4 for mostly correct with minor harmless ambiguity, 3 or lower for reject.
- reason must be one concise English sentence."""


FOUR_WAY_SYSTEM_PROMPT = """You are a strict visual quality inspector for edited image-caption pairs.
You will receive two labeled images and two captions:
- Image A is the original image.
- Image B is the edited image.
- Caption A is the original caption.
- Caption B is the proposed edited caption.

First apply the existing edited-pair quality inspection to Caption B and Image B.
Then additionally evaluate all four image-caption combinations independently.
Return only one JSON object with exactly these fields:
{
  "accept": true,
  "score": 5,
  "caption_a_matches_image_a": true,
  "caption_b_matches_image_b": true,
  "caption_a_matches_image_b": false,
  "caption_b_matches_image_a": false,
  "reason": "..."
}

Existing edited-pair quality rules for accept and score:
- Inspect Image B and Caption B literally.
- Accept only if Image B clearly supports the full proposed Caption B.
- The edited target must be visible and match the replacement phrase.
- Caption A and the original phrase are context for this edited-pair decision; do not
  reject merely because the original phrase is absent from Image B.
- If Image B matches the replacement phrase better than the original phrase, that
  supports acceptance.
- Reject if the target object/action/color/quantity/background is absent, ambiguous,
  wrong, or only weakly suggested.
- Reject if Image B still appears to match the original phrase better than the
  replacement phrase.
- Reject if major unrelated content contradicts Caption B.
- Use score 5 for clearly correct, 4 for mostly correct with minor harmless ambiguity,
  and 3 or lower for reject.

Additional four-way cross-validation rules:
- A match is true only when the image literally and clearly supports the full caption.
- Pay special attention to the changed phrase; it must be visibly supported for a match.
- Do not infer an object, action, attribute, quantity, or setting that is absent or ambiguous.
- Judge each combination independently instead of assuming that an edit succeeded.
- Keep the four decisions logically consistent. If the two images are visually
  indistinguishable, a caption that matches one must also match the other.
- The desired valid edit pattern is true, true, false, false, but report what is actually visible.
- reason must be one concise English sentence summarizing the existing quality verdict
  and the four cross-validation decisions."""

def build_edit_prompt(
    original_caption: str,
    original_word: str,
    new_word: str,
    edit_type: Optional[str] = None,
) -> str:
    target_phrase = original_word
    replacement_phrase = new_word

    if edit_type == "background":
        return (
            f'Replace the visible "{target_phrase}" setting or surface with a clearly '
            f'recognizable "{replacement_phrase}" setting or surface. Make the changed area visually '
            "distinct enough to identify the new setting. Preserve the foreground subjects, "
            "unrelated objects, camera angle, lighting, and style."
        )
    if edit_type == "quantity":
        old_words = phrase_words(original_word)
        counted_subject_words = [word for word in old_words if word not in QUANTITY_WORDS]
        counted_subject = " ".join(counted_subject_words) or "target objects"
        return (
            f'Change the number of visible "{counted_subject}" from "{target_phrase}" to exactly '
            f'"{replacement_phrase}". Add or remove only the required instances, and make every '
            "instance clearly visible and countable. Allow the minimum necessary composition "
            "change. Preserve the background, unrelated objects, lighting, and style."
        )
    if edit_type == "verb":
        return (
            f'Change the main subject\'s visible action from "{target_phrase}" to '
            f'"{replacement_phrase}". Clearly show the new action by changing the subject\'s pose and any '
            "directly involved object as needed. Preserve the subject's identity, background, "
            "unrelated objects, camera angle, lighting, and style."
        )
    if edit_type == "adjective":
        return (
            f'Change the visible appearance of "{target_phrase}" so it is clearly '
            f'"{replacement_phrase}". Modify only that attribute. Preserve the object itself, '
            "background, composition, unrelated objects, lighting, and style."
        )
    if edit_type == "noun":
        return (
            f'Replace the visible "{target_phrase}" with a clearly recognizable "{replacement_phrase}" '
            "in the same location and role. Preserve its approximate size and pose, and preserve "
            "the background, composition, unrelated objects, lighting, and style."
        )
    return (
        f'In the input image, visibly replace "{target_phrase}" with a clearly recognizable '
        f'"{replacement_phrase}". Allow changes required for that replacement only. Preserve '
        "all unrelated content, lighting, camera angle, and style."
    )
