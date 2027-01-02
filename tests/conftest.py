from pathlib import Path

import pytest


@pytest.fixture
def sample_page233_path() -> Path:
    path = Path(__file__).resolve().parent.parent / "samples" / "page_233.jpg"
    if not path.exists():
        pytest.skip("Optional local sample samples/page_233.jpg is not present in this checkout")
    return path
