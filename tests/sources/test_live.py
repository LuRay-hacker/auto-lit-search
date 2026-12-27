"""實際連線的驗收。執行：uv run pytest -m live tests/sources"""

from __future__ import annotations

import pytest

from autolit import sources
from autolit.core import get_paper

pytestmark = pytest.mark.live


@pytest.mark.parametrize("name", ["arxiv", "acl:eacl-2026", "paperlists:colm2026", "openalex"])
def test_fetch_twice_adds_nothing_new(db, settings, name):
    first = sources.fetch(db, settings, sources=[name])
    assert first.errors == {}
    assert first.inserted > 0
    second = sources.fetch(db, settings, sources=[name])
    assert (second.inserted, second.updated) == (0, 0)


def test_enrich_and_fulltext(db, settings):
    sources.fetch(db, settings, sources=["acl:eacl-2026"])
    paper_id = db.one("SELECT id FROM papers ORDER BY id")[0]
    assert sources.enrich(db, settings, [paper_id]) == 1
    assert get_paper(db, paper_id).openalex_id
    assert "bstract" in sources.get_fulltext(db, settings, paper_id)
