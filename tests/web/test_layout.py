"""三欄版面由 app.js 移動節點，這裡確認頁面有它需要的標記。"""

import re

from .conftest import seed_demo, seed_proposal


def test_reader_only_exists_when_there_is_something_to_read(client, db):
    assert 'class="reader"' not in client.get("/").text
    assert 'class="reader"' not in client.get("/proposals").text
    seed_demo(db)
    seed_proposal(db)
    for url in ("/", "/library", "/proposals", "/runs/1"):
        html = client.get(url).text
        assert '<main class="split">' in html and 'class="reader"' in html
        # 沒有 JavaScript 時閱讀區保持隱藏，內容留在卡片裡。
        assert 'aria-label="閱讀區" hidden' in html
    assert 'class="reader"' not in client.get("/library?q=nothingmatches").text
    assert 'class="reader"' not in client.get("/quality").text


def test_every_card_can_move_to_the_reader(client, db):
    seed_demo(db)
    proposal_id = seed_proposal(db)
    for url in ("/", "/library"):
        for card in client.get(url).text.split("<article")[1:]:
            card = card.split("</article>")[0]
            paper_id = re.search(r'data-paper="(\d+)"', card)[1]
            assert f'id="paper-{paper_id}"' in card
            assert card.count('data-copy="title"') == 1 and card.count('class="detail"') == 1
            assert card.count('data-tool="left"') == 1 and card.count('data-tool="mid"') == 1
            # 工具列放 PDF、論文頁面和 Zotero；RIS 留在內容最後。
            tools = card.split('data-tool="mid"')[1].split("</div>")[0]
            assert tools.index("PDF") < tools.index("論文頁面") < tools.index("data-zotero")
            assert "RIS" not in tools and ">RIS</a>" in card
    card = client.get("/proposals").text.split("<article")[1]
    assert f'id="direction-{proposal_id}"' in card and 'data-tool="left"' in card
    # 決定和理由緊接在標題之後。
    assert card.index("採用") < card.index("理由（可不填") < card.index("共同缺口")


def test_navigation_marks_the_page_and_counts_reading_lists(client, db):
    seed_demo(db)
    client.post("/api/papers/2/feedback", json={"context": "weekly", "reading_state": "later"})
    for url, label in {
        "/": "每日新論文",
        "/library?list=full": "每日新論文",
        "/library?list=old": "舊論文庫",
        "/library?list=later": "稍後讀",
        "/library?list=read": "已讀",
        "/library": "全部論文",
        "/history": "判斷紀錄",
    }.items():
        html = client.get(url).text
        side = html.split('<header class="side">')[1].split("</header>")[0]
        assert side.count("aria-current") == 1
        assert label in side.split("aria-current")[1].split("</a>")[0]
        assert 'data-count="later">1<' in side and 'data-count="read"><' in side
    card = client.get("/library").text.split('data-paper="2"')[1]
    assert 'data-mark="later">稍後讀</span>' in card.split("</summary>")[0]
