"""How well the card is printed inside its own borders.

Centring is the one part of grading that is a measurement rather than a
judgement, and it caps the grade on its own: a card whose left border is twice
its right cannot be a 10 whatever else is true of it. It is measured here twice,
by two tests that fail in different ways - colour and detail - and the reading
is only trusted where the two agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# A border cannot plausibly run further in than this fraction of the card.
MAX_BORDER_FRACTION = 0.20
# The two tests must land within this fraction of the card's size to be trusted.
AGREEMENT_FRACTION = 0.025

# What centring alone allows, by grading convention: the worse of the two axes,
# written as the larger side's share. 55/45 is a ten, 60/40 a nine, and so on.
CENTRING_CAPS = ((55.0, 10), (60.0, 9), (65.0, 8), (70.0, 7), (75.0, 6), (80.0, 5), (100.0, 4))


@dataclass(frozen=True)
class Borders:
    left: int
    right: int
    top: int
    bottom: int
    width: int
    height: int

    def horizontal(self) -> float:
        """Share of the left-right border that sits on the left, as a percent."""
        total = self.left + self.right
        return 50.0 if total == 0 else 100.0 * self.left / total

    def vertical(self) -> float:
        total = self.top + self.bottom
        return 50.0 if total == 0 else 100.0 * self.top / total


@dataclass(frozen=True)
class Centring:
    horizontal: float           # percent of the border on the left
    vertical: float             # percent of the border on the top
    worst_side: float           # the larger share of the worse axis, 50-100
    max_grade: int              # the best grade this centring alone allows
    agreed: bool                # did the two tests agree
    confidence: float

    def describe(self) -> str:
        left = round(self.horizontal)
        top = round(self.vertical)
        return f"{left}/{100 - left} left-right, {top}/{100 - top} top-bottom"


def _lines(card: np.ndarray, side: str) -> np.ndarray:
    """The card's pixel lines, ordered from the named edge inward."""
    if side == "left":
        return card.transpose(1, 0, 2)
    if side == "right":
        return card.transpose(1, 0, 2)[::-1]
    if side == "top":
        return card
    return card[::-1]


def _colour_run(card: np.ndarray, side: str) -> int:
    """Walk inward while the line still matches the border's own colour.

    The reference colour is taken from the card's outermost lines rather than
    assumed to be yellow: modern sets print silver, gold and black borders.
    """
    lines = _lines(card, side).astype(np.int16)
    limit = max(4, int(lines.shape[0] * MAX_BORDER_FRACTION))
    span = lines.shape[1]
    middle = slice(int(span * 0.25), int(span * 0.75))
    reference = np.median(lines[2:5, middle].reshape(-1, 3), axis=0)
    for index in range(2, limit):
        close = (np.abs(lines[index, middle] - reference).sum(axis=1) < 70).mean()
        if close < 0.5:
            return index
    return limit


def _detail_run(card: np.ndarray, side: str) -> int:
    """Walk inward while the line is still smooth.

    A border carries no detail; the printed frame and the artwork inside it do.
    This sees the borders the colour test is blind to, above all a yellow card
    whose artwork is also yellow.
    """
    lines = _lines(card, side)
    grey = cv2.cvtColor(np.ascontiguousarray(lines), cv2.COLOR_BGR2GRAY).astype(np.float32)
    depth, span = grey.shape
    limit = max(4, int(depth * MAX_BORDER_FRACTION))
    middle = slice(int(span * 0.25), int(span * 0.75))
    band = grey[:limit, middle]
    # Two ways a line can carry detail: it varies along its length, and it
    # varies from pixel to neighbouring pixel. A border does neither.
    spread = band.std(axis=1)
    roughness = np.abs(np.diff(band, axis=1)).mean(axis=1)
    quiet_spread = max(float(np.median(spread[2:5])), 1.0)
    quiet_roughness = max(float(np.median(roughness[2:5])), 0.5)
    for index in range(2, limit):
        if spread[index] > quiet_spread * 3.0 or roughness[index] > quiet_roughness * 4.0:
            return index
    return limit


def _borders(card: np.ndarray, run) -> Borders:
    height, width = card.shape[:2]
    sides = ("left", "right", "top", "bottom")
    return Borders(*(run(card, side) for side in sides), width, height)


def max_grade_for(worst_side: float) -> int:
    for threshold, grade in CENTRING_CAPS:
        if worst_side <= threshold:
            return grade
    return CENTRING_CAPS[-1][1]


def measure(card: np.ndarray) -> Centring:
    """Measure the card's centring, and say how much to trust the reading."""
    by_colour = _borders(card, _colour_run)
    by_detail = _borders(card, _detail_run)
    height, width = card.shape[:2]
    tolerance = max(3.0, AGREEMENT_FRACTION * min(width, height))
    gaps = [
        abs(getattr(by_colour, side) - getattr(by_detail, side))
        for side in ("left", "right", "top", "bottom")
    ]
    agreed = max(gaps) <= tolerance

    # Both tests stop at the first sign the border has ended, so where they
    # differ the shorter run is the one that found the frame.
    picked = Borders(
        *(min(getattr(by_colour, s), getattr(by_detail, s)) for s in ("left", "right", "top", "bottom")),
        width,
        height,
    )
    horizontal, vertical = picked.horizontal(), picked.vertical()
    worst = max(horizontal, 100 - horizontal, vertical, 100 - vertical)
    spread = max(gaps) / max(tolerance, 1e-6)
    confidence = float(max(0.0, min(1.0, 1.0 - 0.5 * spread)))
    return Centring(horizontal, vertical, worst, max_grade_for(worst), agreed, confidence)
