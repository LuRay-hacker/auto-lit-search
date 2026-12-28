"""標題裡的 LaTeX 只在顯示時轉換。"""

import pytest

from autolit.web.tex import plain_title

from .conftest import seed_demo


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        (r"$\mathbb{R}^{2k}$ is Enough for Top-$k$ Retrieval", "ℝ²ᵏ is Enough for Top-k Retrieval"),
        (r"$\tau$-Knowledge", "τ-Knowledge"),
        (r"M$^\star$: Every Task", "M⋆: Every Task"),
        ("Co$^{2}$In", "Co²In"),
        ("D^2Plan", "D²Plan"),
        ("UniD^{3}: Open", "UniD³: Open"),
        ("Doc-V^*: Coarse", "Doc-V*: Coarse"),
        (r"Relevance is \mathit{not} enough", "Relevance is not enough"),
        ("``Someone Hid It!'': Attacks", "“Someone Hid It!”: Attacks"),
        # 不是數學式，或有一部分轉不了，都保留原樣。
        ("From $5 to $10 per Query", "From $5 to $10 per Query"),
        (r"$\frac{a}{b}^2$ Ranking", r"$\frac{a}{b}^2$ Ranking"),
        ("$x^{Q2}$ Models", "$x^{Q2}$ Models"),
        ("snake_case and C:\\path", "snake_case and C:\\path"),
        ("Plain Title", "Plain Title"),
    ],
)
def test_plain_title(raw, shown):
    assert plain_title(raw) == shown


def test_pages_show_plain_titles_but_keep_the_data(client, db):
    seed_demo(db)
    db.execute("UPDATE papers SET title = ? WHERE id = 1", (r"$\tau$-Bench <b>",))
    html = client.get("/library").text
    assert "τ-Bench &lt;b&gt;" in html and r"$\tau$" not in html
    assert db.one("SELECT title FROM papers WHERE id = 1")[0] == r"$\tau$-Bench <b>"
    assert r"$\tau$-Bench" in client.get("/papers/1.ris").text
