"""Reading the text: what is printed on the card, and what is printed on the slab.

Two different reading jobs. On the card itself the name sits along the top and
the collector number in a corner of the bottom edge, in a small face over
artwork. On a graded slab the label across the top carries the grading company
and the grade, which is the single most commercially important string in the
photograph and the one a mistake is least forgivable on.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

# Grading companies that appear in this dataset.
GRADERS = {
    "PSA": ("psa",),
    "BGS": ("bgs", "beckett"),
    "BCS": ("bcs",),
    "CGC": ("cgc",),
    "SGC": ("sgc",),
    "SGS": ("sgs",),
    "SCA": ("sca",),
    "SFG": ("sfg",),
    "ACE": ("ace", "acegrading"),
    "TAG": ("tag",),
    "PCA": ("pca",),
    "CCC": ("ccc",),
    "COLLECT-AURA": ("collectaura", "collect aura"),
}
# Printed above or beside the name, and never part of it.
CARD_FURNITURE = {
    "trainer", "supporter", "item", "stadium", "tool", "pokemon tool",
    "special energy", "basic energy", "energy", "basic", "stage 1", "stage 2",
    "restored", "v", "vmax", "vstar", "ex", "gx", "break", "level up",
    "evolves from", "put onto", "prism star",
}

_FURNITURE_TOKENS = {
    "trainer", "supporter", "item", "stadium", "tool", "energy", "basic",
    "stage", "restored", "pokemon", "pokemontool", "special", "prism",
}

# Words a grade is written out as, next to the number.
GRADE_WORDS = ("gem", "mint", "mt", "pristine", "nm", "near", "perfect", "black", "label")
NUMBER_PATTERN = re.compile(r"\b(\d{1,3})\s*/\s*(\d{1,3})\b")
GRADE_PATTERN = re.compile(r"\b(10(?:\.0)?|[1-9](?:\.[05])?)\b")


@dataclass(frozen=True)
class TextItem:
    text: str
    confidence: float
    x: float
    y: float
    height: float


@dataclass(frozen=True)
class CardText:
    name: str = ""
    number: str = ""
    name_confidence: float = 0.0
    number_confidence: float = 0.0
    items: list[TextItem] = field(default_factory=list)


@dataclass(frozen=True)
class SlabText:
    grader: str | None = None
    grade: str | None = None
    grader_confidence: float = 0.0
    grade_confidence: float = 0.0
    items: list[TextItem] = field(default_factory=list)


@lru_cache(maxsize=1)
def engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def run(image: np.ndarray) -> list[TextItem]:
    """Every piece of text the reader finds, with where it sits."""
    result, _ = engine()(image)
    items = []
    for box, text, confidence in result or []:
        points = np.asarray(box, dtype=np.float32)
        items.append(
            TextItem(
                text=str(text).strip(),
                confidence=float(confidence),
                x=float(points[:, 0].mean()),
                y=float(points[:, 1].mean()),
                height=float(points[:, 1].max() - points[:, 1].min()),
            )
        )
    return items


def _upscale(crop: np.ndarray, target_height: int) -> np.ndarray:
    if crop.size == 0:
        return crop
    scale = max(1.0, target_height / crop.shape[0])
    if scale <= 1.01:
        return crop
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def card_text(card: np.ndarray) -> CardText:
    """Read the name and the collector number off an upright card.

    Both live in known bands and both are small, so each band is read on its own
    and enlarged first. The name is not a single piece of text: a reader splits
    "Cynthia's Power Weight" into two or three boxes, so the boxes are grouped
    back into lines before the name is chosen, and the card-type words printed
    above it - TRAINER, SUPPORTER, ENERGY - are thrown away first.
    """
    height, width = card.shape[:2]
    bottom = _upscale(card[int(height * 0.90) :, :], 180)
    name, name_confidence = "", 0.0
    # Modern cards name themselves along the very top. Older trainer cards put a
    # banner there and the name below it, so the band widens when nothing is found.
    for depth in (0.17, 0.38):
        band = _upscale(card[: int(height * depth), int(width * 0.03) : int(width * 0.90)], 240)
        name, name_confidence = _name_from(run(band))
        if name:
            break
    bottom_items = run(bottom)
    number, number_confidence = _number_from(bottom_items)
    return CardText(name, number, name_confidence, number_confidence, bottom_items)


def _is_furniture(text: str) -> bool:
    plain = re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()
    return plain in CARD_FURNITURE or plain.startswith("evolves from")


def _lines_of(items: list[TextItem]) -> list[list[TextItem]]:
    """Group text boxes that sit on the same line, left to right."""
    lines: list[list[TextItem]] = []
    for item in sorted(items, key=lambda i: i.y):
        for line in lines:
            reference = line[0]
            if abs(item.y - reference.y) < max(reference.height, item.height) * 0.6:
                line.append(item)
                break
        else:
            lines.append([item])
    return [sorted(line, key=lambda i: i.x) for line in lines]


def _name_from(items: list[TextItem]) -> tuple[str, float]:
    """The name is the largest line of real text along the top of the card."""
    usable = [
        item for item in items
        if any(ch.isalpha() for ch in item.text) and not _is_furniture(item.text)
    ]
    best_text, best_weight, best_confidence = "", 0.0, 0.0
    for line in _lines_of(usable):
        joined = _clean_name(" ".join(item.text for item in line))
        if len(joined) < 2:
            continue
        confidence = sum(i.confidence for i in line) / len(line)
        weight = max(i.height for i in line) * confidence
        if weight > best_weight:
            best_text, best_weight, best_confidence = joined, weight, confidence
    return best_text, best_confidence


def _number_from(items: list[TextItem]) -> tuple[str, float]:
    number, confidence = "", 0.0
    for item in items:
        match = NUMBER_PATTERN.search(item.text.replace(" ", ""))
        if match and item.confidence > confidence:
            number = f"{int(match.group(1))}/{int(match.group(2))}"
            confidence = item.confidence
    return number, confidence


def _clean_name(text: str) -> str:
    """Strip the furniture printed around a card name.

    A card name is surrounded by small print the reader cannot tell from it:
    the card type above it, the hit points and level beside it. The reader also
    mangles those words - STAGE 1 comes back as STAGEI, BASIC as BASIG - so the
    words at either end of the line are matched loosely rather than exactly.
    """
    text = re.sub(r"\b(?:HP\s*)?\d{1,3}\s*HP\b", " ", text, flags=re.I)
    text = re.sub(r"\bHP\b", " ", text, flags=re.I)
    text = re.sub(r"\bL[VY]\.?\s*\d+\b", " ", text, flags=re.I)
    text = re.sub(r"\bput\b.*$", " ", text, flags=re.I)
    text = re.sub(r"\bevolves from\b.*$", " ", text, flags=re.I)
    text = re.sub(r"[^\w'\- ]", " ", text, flags=re.UNICODE)
    # Split runs the reader joined: "Puzzle ofTime" -> "Puzzle of Time".
    text = re.sub(r"(?<=[a-z'])(?=[A-Z][a-z])", " ", text)
    tokens = text.split()
    while tokens and _looks_like_furniture(tokens[0]):
        tokens.pop(0)
    while tokens and _looks_like_furniture(tokens[-1]):
        tokens.pop()
    return " ".join(tokens).strip()


def _looks_like_furniture(token: str) -> bool:
    plain = re.sub(r"[^a-z0-9]", "", token.lower())
    if not plain:
        return True
    if plain in _FURNITURE_TOKENS or plain in ("up", "lv"):
        return True
    if re.fullmatch(r"stage[0-9il]*", plain) or re.fullmatch(r"up\d+", plain):
        return True
    if len(plain) < 4:
        return False
    return any(
        SequenceMatcher(None, plain, word).ratio() >= 0.8 for word in _FURNITURE_TOKENS
    )


def slab_text(photo: np.ndarray) -> SlabText:
    """Read the grading company and the grade off a slab label."""
    items = run(_upscale(photo, 900))
    blob = " ".join(item.text.lower() for item in items)
    squashed = re.sub(r"[^a-z0-9./ ]", "", blob)

    grader, grader_confidence = None, 0.0
    for name, spellings in GRADERS.items():
        for spelling in spellings:
            if re.search(rf"\b{spelling}\b", squashed.replace(" ", "")) or re.search(
                rf"\b{spelling}\b", squashed
            ):
                matched = [i for i in items if spelling in re.sub(r"[^a-z]", "", i.text.lower())]
                confidence = max((i.confidence for i in matched), default=0.5)
                if confidence > grader_confidence:
                    grader, grader_confidence = name, confidence
    grade, grade_confidence = _grade_from(items)
    return SlabText(grader, grade, grader_confidence, grade_confidence, items)


def _grade_from(items: list[TextItem]) -> tuple[str | None, float]:
    """The grade is the number printed largest on the label, beside a grade word."""
    best, best_weight, best_confidence = None, 0.0, 0.0
    for item in items:
        match = GRADE_PATTERN.fullmatch(item.text.strip()) or GRADE_PATTERN.search(item.text)
        if not match:
            continue
        if "/" in item.text:          # a collector number, not a grade
            continue
        weight = item.height * item.confidence
        if any(word in item.text.lower() for word in GRADE_WORDS):
            weight *= 1.5
        if weight > best_weight:
            best, best_weight, best_confidence = match.group(1), weight, item.confidence
    if best is None:
        return None, 0.0
    return (best[:-2] if best.endswith(".0") else best), best_confidence
