"""撤回判斷，以及只有年份的日期。"""

from datetime import date

import pytest

from autolit.core import Paper, PubStatus, get_paper, upsert_paper, withdrawn_papers
from autolit.core.text import says_withdrawn
from autolit.ranking.prefilter import candidate_pool


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        ("arXiv admin note: This paper has been withdrawn by arXiv due to authorship", True),
        ("Withdrawn due to an error in Section 3", True),
        ("Paper withdrawn", True),
        ("12 pages. This paper withdrawn due to an error", True),
        ("Paper withdrawn from ICLR 2026", False),
        ("Withdrawn from ICLR 2026", False),
        ("This manuscript is being withdrawn to revise the content", True),
        ("The authors have withdrawn this manuscript after finding errors", True),
        ("It needs to be withdrawn and re-approved", True),
        ("v2: the main claim of v1 is withdrawn; new experiments", False),
        ("This paper was withdrawn from ICLR 2026", False),
        ("Supersedes the withdrawn arXiv:2510.00001", False),
        ("12 pages", False),
        (None, False),
    ],
)
def test_says_withdrawn(comment, expected):
    assert says_withdrawn(comment) is expected


def test_withdrawn_paper_is_not_a_candidate(db, settings):
    for number, comment in (("2612.00001", "This paper has been withdrawn"), ("2612.00002", None)):
        paper = Paper(
            title=f"P {number}", abstract="A.", arxiv_id=number, published_at=date.today()
        )
        upsert_paper(db, paper, source="arxiv", external_id=number, raw={"comment": comment})
    assert withdrawn_papers(db) == {1}
    assert candidate_pool(db, settings) == [2]


def test_year_only_date_is_not_shown_as_a_day(db):
    published = PubStatus.PUBLISHED
    paper = Paper(title="A", published_at=date(2025, 1, 1), pub_status=published)
    assert (paper.published_at, paper.year) == (None, 2025)
    kept = Paper(title="A", published_at=date(2025, 1, 2), pub_status=published)
    assert kept.published_at == date(2025, 1, 2)
    # 預印本的日期是投稿日，元旦投稿也是真的日期。
    assert Paper(title="A", published_at=date(2025, 1, 1)).published_at == date(2025, 1, 1)
    # 先前存下的日期，讀出時一樣更正。
    upsert_paper(db, kept, source="openalex", external_id="W1")
    db.execute("UPDATE papers SET published_at = '2025-01-01'")
    assert get_paper(db, 1).published_at is None
