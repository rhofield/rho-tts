"""Plan matched styles and group related utterances before splitting."""

import hashlib
import math
import random
import re
from difflib import SequenceMatcher

from .storage import NEUTRAL

STYLES = {
    "neutral": NEUTRAL,
    "excited": "Let your delight come through, with a lively pace.",
    "calm": "Speak softly and evenly, leaving space between phrases.",
    "serious": "Use a measured, firm delivery with a low, steady finish.",
    "reflective": "Sound thoughtful and a little sad, without rushing.",
    "mixed": "Begin uncertainly, then finish with quiet confidence.",
    "angry": "Speak with controlled anger, stressing the words firmly.",
}
DEFAULT_STYLES = ("neutral", "excited", "calm", "serious", "reflective", "mixed")
PILOT_TEXT = (
    "We can take the coastal road home if the weather holds.",
    "Who left a silver key beside the empty flower pot?",
    "The last tram leaves shortly after nine tonight.",
    "I thought the concert tickets had already sold out.",
    "Please bring a pencil and the blue folder from the shelf.",
    "Somewhere behind the bakery a little bell started ringing.",
    "You remembered the name of every child on that trip!",
    "There are twelve steps between the porch and the garden.",
    "Would you like me to read the first page aloud?",
    "When the rain stopped we could hear the river again.",
    "Nobody expected the smallest boat to reach the island first.",
    "The box contains a compass, a map, and a faded photograph.",
    "My neighbour planted lavender along the narrow path.",
    "How did the lantern stay lit through such a storm?",
    "By Thursday morning the old bridge will be open again.",
)
TEST_DIRECTIONS = (
    "Tell me as though this were an ordinary update.",
    "Let a sudden burst of joy colour the final words.",
    "Make the listener feel unhurried and at ease.",
    "Give each important word the weight of a difficult decision.",
    "Let a memory slow your voice as you reach the end.",
    "Hesitate at first and gradually find your resolve.",
    "Let your frustration be heard in a firm, clipped delivery.",
)


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


_DIGIT_WORDS = dict(zip("0123456789", "zero one two three four five six seven eight nine".split()))


def transcript_matches(expected, transcript):
    """Compare spoken words, allowing single-digit transcription formatting."""
    expected_words = words(expected).split()
    actual_words = words(transcript or "").split()
    return bool(expected_words) and (
        [_DIGIT_WORDS.get(word, word) for word in expected_words]
        == [_DIGIT_WORDS.get(word, word) for word in actual_words]
    )


def near(a, b):
    return SequenceMatcher(None, words(a), words(b)).ratio() >= 0.90


def plan(texts, reference_text, seed=42, cfg_scale=4.0, expression_preset="matched", style_cfg=None):
    if not math.isfinite(cfg_scale) or cfg_scale <= 0:
        raise ValueError("CFG must be finite and positive")
    if expression_preset not in ("matched", "balanced"):
        raise ValueError("Choose matched or balanced style coverage")
    scales = dict.fromkeys(DEFAULT_STYLES, cfg_scale) if style_cfg is None else style_cfg
    if not scales or set(scales) - STYLES.keys():
        raise ValueError("Select at least one supported delivery")
    if any(not math.isfinite(scale) or scale <= 0 for scale in scales.values()):
        raise ValueError("Delivery CFG must be finite and positive")
    expressive = [style for style in STYLES if style in scales and style != "neutral"]
    pool = []
    for text in texts:
        text = text.strip()
        if words(text) and words(text) not in words(reference_text) and not any(near(text, other) for other in pool):
            pool.append(text)
    if len(pool) < 5:
        raise ValueError("Supply at least five distinct utterances outside the reference transcript")
    random.Random(seed).shuffle(pool)
    holdout = max(1, len(pool) // 5)
    for i, text in enumerate(pool):
        split = "test" if i < holdout else "val" if i < 2 * holdout else "train"
        for j, (style, direction) in enumerate(STYLES.items()):
            if style not in scales:
                continue
            scale = scales[style]
            if expression_preset == "balanced" and split == "train" and i > 2 * holdout:
                # Keep one matched training sentence and allocate the rest to neutral
                # plus one rotating delivery. Validation/test retain all contrasts.
                if style != "neutral" and style != expressive[i % len(expressive)]:
                    continue
            if split == "test":
                direction = TEST_DIRECTIONS[j]
            key = hashlib.sha256(f"{seed}\0{text}\0{direction}\0{scale}".encode()).hexdigest()
            yield dict(
                sample_id=key[:20],
                text=text,
                instruction=direction,
                style_group=style,
                split=split,
                seed=int(key[:8], 16),
                cfg_scale=scale,
            )
