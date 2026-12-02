import pytest
from app.validation import ValidationError, validate


def test_valid():
    assert validate({"id": "a", "x": [1, 2.5], "y": 1}, 2) == ("a", [1.0, 2.5], 1)


@pytest.mark.parametrize("bad", [
    "not a dict", {"x": [1, 2], "y": 1}, {"id": "", "x": [1, 2], "y": 1},
    {"id": "a" * 65, "x": [1, 2], "y": 1}, {"id": "a", "x": [1], "y": 1},
    {"id": "a", "x": "12", "y": 1}, {"id": "a", "x": [1, float("nan")], "y": 1},
    {"id": "a", "x": [1, float("inf")], "y": 1}, {"id": "a", "x": [1, True], "y": 1},
    {"id": "a", "x": [1, "2"], "y": 1}, {"id": "a", "x": [1, 1e9], "y": 1},
    {"id": "a", "x": [1, 2], "y": 2}, {"id": "a", "x": [1, 2], "y": True},
    {"id": "a", "x": [1, 2]},
])
def test_invalid(bad):
    with pytest.raises(ValidationError):
        validate(bad, 2)
