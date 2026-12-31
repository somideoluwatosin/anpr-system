import pytest

from anpr.plate_format import correct, normalise


def test_normalise_strips_spaces_and_symbols():
    assert normalise(" ab12-cde ") == "AB12CDE"


@pytest.mark.parametrize("raw, expected", [
    ("AB12 CDE", "AB12 CDE"),   # already correct
    ("AB12 CD3", "AB12 CDE"),   # 3 read instead of E
    ("AB1Z CDE", "AB12 CDE"),   # Z read instead of 2
    ("0X65 KLM", "OX65 KLM"),   # 0 read instead of O
    ("LS7O ABC", "LS70 ABC"),   # O read instead of 0
])
def test_current_format_corrections(raw, expected):
    assert correct(raw).display() == expected


def test_prefix_and_suffix_formats():
    assert correct("A123 BCD").format == "prefix"
    assert correct("ABC 123D").format == "suffix"


def test_correction_count():
    assert correct("AB12 CDE").corrections == 0
    assert correct("0B1Z CD3").corrections == 3


def test_valid_older_plate_is_not_forced_into_current_format():
    # A812 CDE is a real prefix-style plate, so it must not be "fixed" to AB12 CDE
    reading = correct("A812 CDE")
    assert reading.format == "prefix" and reading.corrections == 0


@pytest.mark.parametrize("raw", ["", "HELLO", "AB12CDEFG", "AB12 C#E"])
def test_invalid_readings(raw):
    assert not correct(raw).is_valid
