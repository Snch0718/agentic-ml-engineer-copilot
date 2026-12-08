
import pytest

from app.agent.tools import calculate


def test_addition():
    assert calculate("10 + 5") == 15


def test_subtraction():
    assert calculate("20 - 8") == 12


def test_multiplication():
    assert calculate("12 * 8") == 96


def test_division():
    assert calculate("100 / 4") == 25


def test_exponentiation():
    assert calculate("2 ** 5") == 32


def test_negative_numbers():
    assert calculate("-10 + 5") == -5


def test_division_by_zero():
    with pytest.raises(ValueError):
        calculate("10 / 0")


def test_unsupported_operation():
    with pytest.raises(ValueError):
        calculate("10 % 3")


def test_invalid_expression():
    with pytest.raises(ValueError):
        calculate("hello")
