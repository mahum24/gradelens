"""Scoring the thing that matters: would a grader have had to redo this?

Each stage is scored against the labels the datasets actually carry - the card
corners, the catalogue id, the grading company and grade on the slab - and then
the decision itself is scored: how often the system issued a catalogue entry on
its own, and how often it was wrong to.
"""
from __future__ import annotations

import json
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from . import centring as centring_module
from . import data, identify, read, rectify, tcgdex

GOOD_OVERLAP = 0.75


@dataclass
class Row:
    file_name: str
    subset: str
    truth_card_id: str | None
    truth_grader: str | None
    truth_grade: str | None
    overlap: float | None = None
    detected: bool = False
    visual_top1: str | None = None
    visual_top5: list[str] | None = None
    reranked_top1: str | None = None
    identity_confidence: float = 0.0
    read_grader: str | None = None
    read_grade: str | None = None
    grade_confidence: float = 0.0
    centring_worst: float | None = None
    centring_agreed: bool = False
    decision: str = "escalate"
    reasons: list[str] | None = None


def _plain_id(card_id: str | None) -> str | None:
    """Strip the language prefix the photo set puts on some ids."""
    if not card_id:
        return None
    return card_id.split(":", 1)[-1]


def score_photo(
    photo: data.Photo,
    index: identify.Index,
    embedder: identify.Embedder,
    catalogue_ids: set[str],
) -> Row | None:
    image = cv2.imread(str(photo.image_path))
    if image is None:
        return None
    height, width = image.shape[:2]
    row = Row(
        file_name=photo.file_name,
        subset=photo.subset,
        truth_card_id=_plain_id(photo.card_id),
        truth_grader=photo.grader,
        truth_grade=photo.grade,
        reasons=[],
    )

    truth_quad = (
        rectify.quad_from_normalised(photo.quad, width, height) if photo.quad else None
    )
    found = rectify.detect(image)
    if found is not None and truth_quad is not None:
        row.overlap = rectify.iou(rectify.order_corners(found.quad),
                                  rectify.order_corners(truth_quad), (height, width))
        row.detected = row.overlap >= GOOD_OVERLAP

    # Later stages are scored on the card itself, using the dataset's corners,
    # so that a miss here is a miss of reading rather than of finding.
    quad = truth_quad if truth_quad is not None else (found.quad if found else None)
    if quad is None:
        row.reasons = ["no card found in the photograph"]
        return row
    card = rectify.warp(image, rectify.order_corners(quad))

    text = read.card_text(card)
    vector = embedder([card])[0]
    shortlist = index.search(vector)
    row.visual_top1 = shortlist[0].card_id if shortlist else None
    row.visual_top5 = [c.card_id for c in shortlist[:5]]
    found_identity = identify.rerank(shortlist, text.name, text.number)
    row.reranked_top1 = found_identity.best.card_id if found_identity.best else None
    row.identity_confidence = found_identity.confidence

    measured = centring_module.measure(card)
    row.centring_worst = measured.worst_side
    row.centring_agreed = measured.agreed

    if photo.grader or photo.grade:
        slab = read.slab_text(image)
        row.read_grader, row.read_grade = slab.grader, slab.grade
        row.grade_confidence = slab.grade_confidence

    reasons = []
    if found is None or found.confidence < 0.55:
        reasons.append("card outline uncertain")
    if found_identity.confidence < 0.55:
        reasons.append("catalogue match not clear of the runner-up")
    if row.truth_card_id and row.truth_card_id not in catalogue_ids:
        reasons.append("card is outside the held catalogue")
    if photo.grader and row.grade_confidence < 0.80:
        reasons.append("grade read with low confidence")
    row.reasons = reasons
    row.decision = "automatic" if not reasons else "escalate"
    return row


def _share(values: list[bool]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def summarise(rows: list[Row], catalogue_ids: set[str]) -> dict:
    with_quad = [r for r in rows if r.overlap is not None]
    in_catalogue = [
        r for r in rows if r.truth_card_id and r.truth_card_id in catalogue_ids
    ]
    slabs = [r for r in rows if r.truth_grade]
    graders = [r for r in rows if r.truth_grader]
    agreed = [r for r in rows if r.centring_agreed and r.centring_worst is not None]

    automatic = [r for r in in_catalogue if r.decision == "automatic"]
    escalated = [r for r in in_catalogue if r.decision != "automatic"]

    summary = {
        "photographs": len(rows),
        "detection": {
            "scored": len(with_quad),
            "found_at_iou_75": _share([r.detected for r in with_quad]),
            "median_iou": round(median([r.overlap for r in with_quad]), 4) if with_quad else 0.0,
        },
        "identification": {
            "catalogue_size": len(catalogue_ids),
            "scored": len(in_catalogue),
            "visual_only_top1": _share([r.visual_top1 == r.truth_card_id for r in in_catalogue]),
            "visual_only_top5": _share(
                [r.truth_card_id in (r.visual_top5 or []) for r in in_catalogue]
            ),
            "with_text_rerank_top1": _share(
                [r.reranked_top1 == r.truth_card_id for r in in_catalogue]
            ),
            "top1_when_automatic": _share(
                [r.reranked_top1 == r.truth_card_id for r in automatic]
            ),
            "top1_when_escalated": _share(
                [r.reranked_top1 == r.truth_card_id for r in escalated]
            ),
        },
        "slab_label": {
            "grader_scored": len(graders),
            "grader_accuracy": _share([r.read_grader == r.truth_grader for r in graders]),
            "grade_scored": len(slabs),
            "grade_accuracy": _share([r.read_grade == r.truth_grade for r in slabs]),
            "grade_accuracy_when_confident": _share(
                [r.read_grade == r.truth_grade for r in slabs if r.grade_confidence >= 0.80]
            ),
            "grade_confident_share": _share([r.grade_confidence >= 0.80 for r in slabs]),
        },
        "centring": {
            "measurements_agreed": _share([r.centring_agreed for r in rows if r.centring_worst]),
            "median_worst_side": round(
                median([r.centring_worst for r in agreed]), 2) if agreed else 0.0,
            "by_grade": _centring_by_grade(agreed),
            "grade_correlation": _correlation(agreed),
        },
        "decisions": {
            "scored": len(in_catalogue),
            "automatic_share": _share([r.decision == "automatic" for r in in_catalogue]),
            "wrong_identity_among_automatic": sum(
                r.reranked_top1 != r.truth_card_id for r in automatic
            ),
            "automatic_count": len(automatic),
        },
    }
    return summary


def _grade_value(grade: str | None) -> float | None:
    try:
        return float(grade)
    except (TypeError, ValueError):
        return None


def _centring_by_grade(rows: list[Row]) -> dict:
    """Measured centring, grouped by the grade the card was actually given.

    There is no centring label anywhere in either dataset, so this is the
    external check in its place: a card graded 10 should measure better centred
    than a card graded 7. If the measurement were noise, the groups would not
    separate.
    """
    buckets: dict[str, list[float]] = {}
    for row in rows:
        value = _grade_value(row.truth_grade)
        if value is None or row.centring_worst is None:
            continue
        key = "10" if value >= 10 else "9 - 9.5" if value >= 9 else "8 - 8.5" if value >= 8 else "below 8"
        buckets.setdefault(key, []).append(row.centring_worst)
    return {
        key: {"cards": len(values), "median_worst_side": round(median(values), 2)}
        for key, values in sorted(buckets.items())
    }


def _correlation(rows: list[Row]) -> float:
    """Spearman correlation between the grade given and how centred we measure it."""
    pairs = [
        (_grade_value(r.truth_grade), r.centring_worst)
        for r in rows
        if _grade_value(r.truth_grade) is not None and r.centring_worst is not None
    ]
    if len(pairs) < 20:
        return 0.0
    grades = np.array([p[0] for p in pairs], dtype=float)
    worst = np.array([p[1] for p in pairs], dtype=float)
    rank = lambda values: np.argsort(np.argsort(values)).astype(float)
    a, b = rank(grades), rank(worst)
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return round(float((a * b).sum() / denominator), 4) if denominator else 0.0


def run(
    root: Path,
    subsets: tuple[str, ...],
    limit: int | None = None,
    split: str = "test",
) -> tuple[list[Row], dict]:
    """Score the pipeline on the datasets' own fixed, seeded split."""
    cards = tcgdex.load(root)
    catalogue_ids = {card.card_id for card in cards}
    embedder = identify.Embedder()
    index = identify.Index.build(cards, embedder, cache=root / "tcgdex_vectors.npz")
    rows: list[Row] = []
    for subset in subsets:
        images = [
            p for p in data.photos(root, subset)
            if not p.lot and (split == "all" or p.split == split)
        ]
        if limit:
            images = images[:limit]
        for photo in images:
            row = score_photo(photo, index, embedder, catalogue_ids)
            if row is not None:
                rows.append(row)
    return rows, summarise(rows, catalogue_ids)


def write_report(
    root: Path,
    subsets: tuple[str, ...],
    out: Path,
    limit: int | None = None,
    split: str = "test",
) -> Path:
    rows, summary = run(root, subsets, limit, split)
    summary["split"] = split
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evaluation.json"
    path.write_text(json.dumps({"summary": summary, "rows": [r.__dict__ for r in rows]}, indent=2))
    return path


def _comparable(text: str) -> str:
    """Compare names without accents: Pokedex and Pokedex are the same read."""
    stripped = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in stripped if not unicodedata.combining(ch)).lower().strip()


def ocr_benchmark(root: Path, limit: int | None = None) -> dict:
    """How well the text reader does when the capture is perfect.

    Scored on the 807 held-out official scans of
    netprtony/pokemon-cards-image-and-annotations, whose name and collector
    number were labelled independently of anything here. It is the ceiling: on a
    photograph the same reader has glare, angle and plastic to fight through.
    """
    import cv2

    cards = data.load_catalogue_split(root, "test") if hasattr(data, "load_catalogue_split") else [
        c for c in data.catalogue(root) if "/test/" in str(c.image_path)
    ]
    if limit:
        cards = cards[:limit]
    name_hits = number_hits = both = 0
    for card in cards:
        image = cv2.imread(str(card.image_path))
        if image is None:
            continue
        text = read.card_text(image)
        name_ok = _comparable(text.name) == _comparable(card.name)
        number_ok = text.number.replace(" ", "") == card.number.replace(" ", "")
        name_hits += name_ok
        number_hits += number_ok
        both += name_ok and number_ok
    total = max(len(cards), 1)
    return {
        "scans": len(cards),
        "name_accuracy": round(name_hits / total, 4),
        "number_accuracy": round(number_hits / total, 4),
        "both_correct": round(both / total, 4),
    }


def centring_benchmark(root: Path, sample: int = 200, seed: int = 5) -> dict:
    """How often the two border measurements agree when the capture is perfect.

    The photographs are the real test, but without this figure there is no way
    to tell a measurement that is wrong from one that is being defeated by
    glare, angle and slab plastic. Scored on the same held-out official scans
    as the reading benchmark.
    """
    import random

    import cv2
    import numpy as np

    from . import centring as centring_module

    cards = [c for c in data.catalogue(root) if f"{os.sep}test{os.sep}" in str(c.image_path)]
    random.Random(seed).shuffle(cards)
    cards = cards[:sample]
    agreed, worst = 0, []
    for card in cards:
        image = cv2.imread(str(card.image_path))
        if image is None:
            continue
        # The scans are padded onto a flat canvas; crop back to the card.
        padding = np.median(
            np.concatenate([image[:4, :4].reshape(-1, 3), image[-4:, :4].reshape(-1, 3)]),
            axis=0,
        )
        different = np.abs(image.astype(int) - padding).sum(axis=2) > 40
        columns = np.where(different.sum(axis=0) > image.shape[0] * 0.3)[0]
        rows = np.where(different.sum(axis=1) > image.shape[1] * 0.3)[0]
        if columns.size == 0 or rows.size == 0:
            continue
        cropped = image[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        measured = centring_module.measure(cropped)
        agreed += measured.agreed
        worst.append(measured.worst_side)
    total = max(len(worst), 1)
    return {
        "scans": len(worst),
        "measurements_agreed": round(agreed / total, 4),
        "median_worst_side": round(float(median(worst)), 2) if worst else 0.0,
    }
