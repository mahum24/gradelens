"""One photograph in, one decision out.

The decision is the product. A grading company does not want a guess about
which card this is: it wants the catalogue entry when the system is sure, and
the photograph in a person's queue when it is not, with the reason written down.
Everything before this module produces a number; this module is where the
numbers are allowed, or not allowed, to stand in for a grader.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import centring as centring_module
from . import identify, read, rectify

# Below these, a person looks at it.
DETECTION_FLOOR = 0.55
IDENTITY_FLOOR = 0.55
# A slab's grade is commercially load-bearing; it is held to a higher bar.
GRADE_FLOOR = 0.80


@dataclass(frozen=True)
class Result:
    card_id: str | None = None
    card_name: str | None = None
    card_number: str | None = None
    grader: str | None = None
    grade: str | None = None
    centring: centring_module.Centring | None = None
    detection_confidence: float = 0.0
    identity_confidence: float = 0.0
    decision: str = "escalate"          # "automatic" or "escalate"
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    label: str = ""
    shortlist: list[identify.Candidate] = field(default_factory=list)


def process(
    image: np.ndarray,
    index: identify.Index,
    embedder: identify.Embedder,
    quad: np.ndarray | None = None,
    expect_slab: bool = False,
) -> Result:
    """Read a photograph end to end.

    `quad` lets a caller supply known corners, which is how the later stages are
    scored on their own; left out, the card is found by the detector.
    """
    reasons: list[str] = []
    notes: list[str] = []

    if quad is None:
        detection = rectify.detect(image)
        if detection is None:
            return Result(decision="escalate", reasons=["no card found in the photograph"])
        quad, detection_confidence, method = detection.quad, detection.confidence, detection.method
        if method == "min-area-rect":
            notes.append("card outline recovered from a rotated box, not a clean quadrilateral")
    else:
        detection_confidence = 1.0

    card = rectify.warp(image, np.asarray(quad, dtype=np.float32))
    if detection_confidence < DETECTION_FLOOR:
        reasons.append(f"card outline uncertain ({detection_confidence:.2f})")

    text = read.card_text(card)
    vector = embedder([card])[0]
    found = identify.rerank(index.search(vector), text.name, text.number)
    best = found.best
    if best is None:
        reasons.append("nothing in the catalogue resembled this card")
    elif found.confidence < IDENTITY_FLOOR:
        reasons.append(f"catalogue match not clear of the runner-up ({found.confidence:.2f})")

    measured = centring_module.measure(card)
    if not measured.agreed:
        notes.append("the two border measurements disagree; centring is indicative only")

    grader = grade = None
    if expect_slab:
        slab = read.slab_text(image)
        grader, grade = slab.grader, slab.grade
        if grade is None:
            reasons.append("no grade could be read from the slab label")
        elif slab.grade_confidence < GRADE_FLOOR:
            reasons.append(f"grade read with low confidence ({slab.grade_confidence:.2f})")
        if grader is None:
            notes.append("grading company not identified from the label")

    decision = "automatic" if not reasons else "escalate"
    return Result(
        card_id=best.card_id if best else None,
        card_name=best.name if best else text.name or None,
        card_number=best.number if best else text.number or None,
        grader=grader,
        grade=grade,
        centring=measured,
        detection_confidence=float(detection_confidence),
        identity_confidence=found.confidence,
        decision=decision,
        reasons=reasons,
        notes=notes,
        label=compose_label(best, grader, grade, measured),
        shortlist=found.candidates[:5],
    )


def compose_label(
    card: identify.Candidate | None,
    grader: str | None,
    grade: str | None,
    measured: centring_module.Centring | None,
) -> str:
    """The line that would be printed on the slab, or written on the job sheet."""
    parts: list[str] = []
    if card is not None:
        parts.append(card.name or card.card_id)
        set_code = card.card_id.rsplit("-", 1)[0].upper()
        parts.append(f"{set_code} {card.number or ''}".strip())
    if grader and grade:
        parts.append(f"{grader} {grade}")
    if measured is not None and measured.agreed:
        parts.append(f"centring {measured.describe()}")
    return "  |  ".join(part for part in parts if part)


def read_image(path) -> np.ndarray | None:
    image = cv2.imread(str(path))
    return image
