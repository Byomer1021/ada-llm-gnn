"""The tables in the documents are the measurements in results/*.json."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from tables import TABLES  # noqa: E402


@pytest.mark.parametrize("document, part", [(d, p) for d, parts in TABLES.items() for p in parts],
                         ids=lambda x: getattr(x, "__name__", x))
def test_every_table_is_in_its_document(document, part):
    text = (ROOT / document).read_text(encoding="utf-8")
    assert "\n".join(part()) in text
