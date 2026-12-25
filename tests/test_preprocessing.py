import numpy as np

from src.preprocessing import (
    crop_license_plate,
    preprocess_plate
)


def test_valid_crop():

    image = np.zeros(
        (200, 300, 3),
        dtype=np.uint8
    )

    crop = crop_license_plate(
        image,
        [50, 50, 200, 100],
        padding=0
    )

    assert crop.shape == (50, 150, 3)


def test_crop_boundary():

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    crop = crop_license_plate(
        image,
        [-20, -20, 50, 50],
        padding=0
    )

    assert crop.shape == (50, 50, 3)


def test_invalid_crop():

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    crop = crop_license_plate(
        image,
        [80, 80, 20, 20],
        padding=0
    )

    assert crop is None


def test_empty_plate():

    assert preprocess_plate(None) == {}


def test_preprocessing_variants():

    plate = np.full(
        (40, 150, 3),
        180,
        dtype=np.uint8
    )

    variants = preprocess_plate(plate)

    assert len(variants) == 6

    assert set(variants) == {
        "original",
        "grayscale",
        "enhanced",
        "sharpened",
        "binary",
        "adaptive"
    }

    for image in variants.values():

        assert image.size > 0
        assert image.dtype == np.uint8