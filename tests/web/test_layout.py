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
            assert "RIS" not in tools and ">匯出 RIS</a>" in card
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


def test_calibration_uses_the_same_step_buttons(client, db):
    seed_demo(db)
    client.post("/api/calibration", json={})
    html = client.get("/calibration?n=1").text
    previous, following = re.findall(r"<a[^>]*aria-label=\"[上下]一篇\"[^>]*>", html)
    assert 'aria-disabled="true"' in previous and "href" not in previous
    assert "data-next" in following and "n=2" in following


def test_tour_is_offered_on_every_page_without_needing_scripts(client, db):
    for url in ("/", "/library", "/proposals", "/quality", "/history", "/nope"):
        html = client.get(url).text
        # 詢問視窗預設關閉；重看教學的按鈕在側欄和「更多」各一個，沒有 JavaScript 時隱藏。
        assert '<dialog id="tour-ask"' in html and "<dialog open" not in html
        assert html.count("data-tour hidden>") == 2 and "/static/tour.js?v=" in html
        assert "以後不用再問" in html and " checked" not in html.split("data-tour-never")[1][:20]


def test_tour_script_cannot_change_data(client):
    script = client.get("/static/tour.js").text
    assert script and not re.search(r"fetch|XMLHttpRequest|sendBeacon|submit|/api/", script)
    # 教學會前往的頁面都要存在。
    for page in set(re.findall(r'page: "([^"]+)"', script)):
        assert client.get(page).status_code == 200
