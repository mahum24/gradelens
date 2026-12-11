import numpy as np
import pytest

from gradelens import rectify


def test_corners_are_ordered_clockwise_from_the_top_left():
    scrambled = np.array([[10, 90], [90, 10], [10, 10], [90, 90]], dtype=np.float32)
    ordered = rectify.order_corners(scrambled)
    assert ordered.tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_normalised_corners_become_pixels():
    quad = rectify.quad_from_normalised([[0, 0], [1, 0], [1, 1], [0, 1]], 200, 100)
    assert quad.tolist() == [[0, 0], [200, 0], [200, 100], [0, 100]]


def test_a_card_shaped_rectangle_is_found_in_a_plain_photograph():
    photo = np.full((600, 600, 3), 30, np.uint8)
    photo[100:540, 180:495] = 240          # 315 x 440, a card's proportions
    found = rectify.detect(photo)
    assert found is not None
    assert found.confidence > 0.6
    corners = found.quad
    assert abs(corners[0][0] - 180) < 6 and abs(corners[0][1] - 100) < 6


def test_an_empty_photograph_yields_no_card():
    assert rectify.detect(np.full((400, 400, 3), 128, np.uint8)) is None


def test_warping_a_rotated_card_restores_its_proportions():
    photo = np.zeros((600, 600, 3), np.uint8)
    quad = np.array([[120, 90], [430, 140], [400, 520], [95, 470]], dtype=np.float32)
    import cv2

    cv2.fillPoly(photo, [quad.astype(np.int32)], (255, 255, 255))
    flattened = rectify.warp(photo, quad)
    assert flattened.shape == (rectify.OUTPUT_HEIGHT, rectify.OUTPUT_WIDTH, 3)
    assert flattened[:, :, 0].mean() > 230     # the card fills the frame


def test_identical_quads_overlap_completely():
    quad = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32)
    assert rectify.iou(quad, quad, (100, 100)) == pytest.approx(1.0, abs=1e-6)


def test_quads_that_half_overlap_score_a_third():
    first = np.array([[0, 0], [50, 0], [50, 100], [0, 100]], dtype=np.float32)
    second = np.array([[25, 0], [75, 0], [75, 100], [25, 100]], dtype=np.float32)
    assert rectify.iou(first, second, (100, 100)) == pytest.approx(1 / 3, abs=0.02)
