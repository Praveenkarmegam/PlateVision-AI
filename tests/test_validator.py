import pytest

from src.validator import (
    clean_plate_text,
    validate_plate_format
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("tn 70 ab 1234", "TN70AB1234"),
        ("TN-70-AB-1234", "TN70AB1234"),
        ("ka01aa9999", "KA01AA9999"),
        ("", ""),
        ("!@#$", ""),
        ("24 BH 1234 AA", "24BH1234AA")
    ]
)
def test_clean_plate_text(raw, expected):

    assert clean_plate_text(raw) == expected


@pytest.mark.parametrize(
    "plate",
    [
        "TN70AB1234",
        "KA01AA9999",
        "DL8CAF1234",
        "MH12AB1234",
        "24BH1234AA",
        "TG09AB1234"
    ]
)
def test_supported_plate_formats(plate):

    assert validate_plate_format(plate)["valid"]


@pytest.mark.parametrize(
    "plate",
    [
        "",
        "HELLO",
        "123456789",
        "XX70AB1234",
        "TNABCD",
        "TN70AB123456"
    ]
)
def test_unsupported_plate_formats(plate):

    assert not validate_plate_format(plate)["valid"]