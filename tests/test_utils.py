import io
import pytest
import numpy as np

from PIL import Image

from src.utils import (
    decode_image,
    encode_image,
    to_rgb
)


def create_test_image():

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (200, 100),
        color="red"
    ).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def test_valid_image():

    image = decode_image(
        create_test_image()
    )

    assert image.shape == (100, 200, 3)


def test_empty_image():

    with pytest.raises(ValueError):

        decode_image(b"")


def test_corrupted_image():

    with pytest.raises(ValueError):

        decode_image(b"invalid image")


def test_unsupported_format():

    buffer = io.BytesIO()

    Image.new(
        "RGB",
        (100, 100)
    ).save(
        buffer,
        format="GIF"
    )

    with pytest.raises(ValueError):

        decode_image(buffer.getvalue())


def test_image_encoding():

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    encoded = encode_image(image)

    assert isinstance(encoded, bytes)

    assert len(encoded) > 0


def test_rgb_conversion():

    bgr = np.array(
        [[[255, 0, 0]]],
        dtype=np.uint8
    )

    rgb = to_rgb(bgr)

    assert rgb.tolist() == [[[0, 0, 255]]]