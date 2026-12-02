import io
import pytest
from app.jsonlog import JsonLogger


@pytest.fixture
def quiet():
    return JsonLogger(io.StringIO())
