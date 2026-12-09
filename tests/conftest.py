import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inventory_agent.data import build_database, connect  # noqa: E402


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("db") / "inventory.db")


@pytest.fixture()
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()
