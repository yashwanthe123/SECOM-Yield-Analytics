import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import get_spark  # noqa: E402


@pytest.fixture(scope="session")
def spark():
    s = get_spark("secom-tests")
    yield s
    s.stop()
