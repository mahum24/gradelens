"""Find the card in a photograph and flatten it.

Everything downstream - reading the card, matching it to the catalogue,
measuring its borders - assumes an upright, rectangular card. A photograph
gives none of that: the card is at an angle, in a sleeve, behind the plastic of
a slab, under a desk lamp. This module turns the photograph into the card.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# A Pokemon card is 63 x 88 mm.
CARD_ASPECT = 63.0 / 88.0
# The upright card every later stage works on.
OUTPUT_WIDTH = 630
OUTPUT_HEIGHT = 880
# A detected quad is only plausible if its shape is close to a real card's.
ASPECT_TOLERANCE = 0.22
MIN_AREA_FRACTION = 0.04


@dataclass(frozen=True)
class Detection:
    quad: np.ndarray        # 4x2, pixels, ordered TL TR BR BL
    confidence: float       # 0-1: how card-shaped and how clean the find was
    method: str             # which strategy produced it


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points TL, TR, BR, BL."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_sum = points.sum(axis=1)
    by_difference = np.diff(points, axis=1).ravel()
    return np.array(
        [
            points[np.argmin(by_sum)],      # top-left: smallest x+y
            points[np.argmin(by_difference)],  # top-right: smallest y-x
            points[np.argmax(by_sum)],      # bottom-right
            points[np.argmax(by_difference)],  # bottom-left
        ],
        dtype=np.float32,
    )


def quad_from_normalised(quad: list[list[float]], width: int, height: int) -> np.ndarray:
    """The datasets store corners as fractions of the image; make them pixels."""
    return np.array([[x * width, y * height] for x, y in quad], dtype=np.float32)


def _aspect_penalty(quad: np.ndarray) -> float:
    """How far the quad's shape is from a card's, as a 0-1 score (1 = perfect)."""
    top = np.linalg.norm(quad[1] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    short, long = sorted([(top + bottom) / 2, (left + right) / 2])
    if long <= 0:
        return 0.0
    error = abs(short / long - CARD_ASPECT) / CARD_ASPECT
    return float(max(0.0, 1.0 - error / ASPECT_TOLERANCE))


def _candidates(image: np.ndarray) -> list[np.ndarray]:
    """Four-cornered shapes that could be a card, largest first."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey = cv2.bilateralFilter(grey, 7, 60, 60)
    found: list[np.ndarray] = []
    for low, high in ((30, 90), (50, 150), (80, 220)):
        edges = cv2.Canny(grey, low, high)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            for epsilon in (0.02, 0.04):
                approximation = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                if len(approximation) == 4 and cv2.isContourConvex(approximation):
                    found.append(order_corners(approximation))
                    break
    return found


def detect(image: np.ndarray) -> Detection | None:
    """Find the card. Returns None when nothing card-shaped stands out."""
    height, width = image.shape[:2]
    area = float(height * width)
    best: Detection | None = None
    for quad in _candidates(image):
        quad_area = cv2.contourArea(quad.astype(np.float32))
        if quad_area < area * MIN_AREA_FRACTION:
            continue
        shape = _aspect_penalty(quad)
        if shape <= 0:
            continue
        # Prefer a card-shaped quad that fills a good part of the frame, but do
        # not let sheer size beat shape: a photo's own border is large and square.
        size = min(1.0, quad_area / (area * 0.6))
        confidence = 0.7 * shape + 0.3 * size
        if best is None or confidence > best.confidence:
            best = Detection(quad, float(confidence), "contour")
    if best is not None:
        return best

    # Nothing closed and convex: fall back to the tightest rotated rectangle
    # around the strongest edges, and say so in the confidence.
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.bilateralFilter(grey, 7, 60, 60), 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < area * MIN_AREA_FRACTION:
        return None
    quad = order_corners(cv2.boxPoints(cv2.minAreaRect(biggest)))
    return Detection(quad, 0.35 * _aspect_penalty(quad), "min-area-rect")


def warp(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Flatten the card described by the quad into an upright image."""
    target = np.array(
        [[0, 0], [OUTPUT_WIDTH - 1, 0], [OUTPUT_WIDTH - 1, OUTPUT_HEIGHT - 1], [0, OUTPUT_HEIGHT - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(order_corners(quad), target)
    return cv2.warpPerspective(image, matrix, (OUTPUT_WIDTH, OUTPUT_HEIGHT))


def iou(first: np.ndarray, second: np.ndarray, shape: tuple[int, int]) -> float:
    """Overlap between two quads, as a fraction of their union."""
    height, width = shape
    canvases = []
    for quad in (first, second):
        canvas = np.zeros((height, width), np.uint8)
        cv2.fillPoly(canvas, [quad.astype(np.int32)], 1)
        canvases.append(canvas)
    intersection = float((canvases[0] & canvases[1]).sum())
    union = float((canvases[0] | canvases[1]).sum())
    return intersection / union if union else 0.0
