from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA
