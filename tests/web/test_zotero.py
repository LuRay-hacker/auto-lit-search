from __future__ import annotations

import json

import httpx
import pytest

from autolit.core import Paper, PubStatus
from autolit.web.ris import to_ris
from autolit.web.zotero import Zotero, ZoteroError, to_item

from .conftest import seed_demo


class FakeZotero:
    """依 Zotero 本機 API 的規則回應：授權、單次金鑰、伺服器編號。"""

    def __init__(self, answer: str = "always") -> None:
        self.answer = answer
        self.items: list[dict] = []
        self.keys: dict[str, bool] = {}
        self.prompts = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        headers = {"Zotero-Server-ID": "server-1"}
        path = request.url.path
        if request.method == "GET":
            return httpx.Response(200, headers=headers, json=self.items if "items" in path else [])
        assert request.headers["Zotero-Server-ID"] == "server-1"
        if path == "/api/local/authorize":
            self.prompts += 1
            if self.answer == "deny":
                return httpx.Response(403, headers=headers, json={"denied": True})
            key, remember = f"key-{self.prompts}", self.answer == "always"
            self.keys[key] = remember
            return httpx.Response(200, headers=headers, json={"key": key, "remember": remember})
        key = request.headers["Zotero-API-Key"]
        if key not in self.keys:
            return httpx.Response(401, headers=headers)
        if not self.keys[key]:
            del self.keys[key]
        item = {"key": f"ITEM{len(self.items)}", "data": json.loads(request.content)[0]}
        self.items.append(item)
        return httpx.Response(
            200, headers=headers, json={"successful": {"0": item}, "unchanged": {}, "failed": {}}
        )


PAPER = Paper(
    title="Robust RAG", authors=["Ada Lovelace", "Turing, Alan", "OpenAI"], arxiv_id="2601.00001"
)


def client_for(tmp_path, fake) -> Zotero:
    return Zotero(tmp_path, transport=httpx.MockTransport(fake))


def test_always_allow_prompts_once_and_does_not_duplicate(tmp_path):
    fake = FakeZotero()
    with client_for(tmp_path, fake) as z:
        assert z.save(PAPER) == ("ITEM0", True)
        assert z.save(PAPER) == ("ITEM0", False)
        assert z.save(Paper(title="Another")) == ("ITEM1", True)
    assert fake.prompts == 1 and len(fake.items) == 2


def test_one_time_key_is_not_stored(tmp_path):
    fake = FakeZotero("once")
    with client_for(tmp_path, fake) as z:
        z.save(PAPER)
        z.save(Paper(title="Another"))
        assert not z.key_file.exists()
    assert fake.prompts == 2


def test_revoked_key_asks_again(tmp_path):
    fake = FakeZotero()
    with client_for(tmp_path, fake) as z:
        z.save(PAPER)
        fake.keys.clear()
        assert z.save(Paper(title="Another"))[1]
    assert fake.prompts == 2


def test_denied_saves_nothing(tmp_path):
    fake = FakeZotero("deny")
    with client_for(tmp_path, fake) as z, pytest.raises(ZoteroError, match="拒絕"):
        z.save(PAPER)
    assert not fake.items


def test_closed_disabled_and_old_versions_are_explained(tmp_path):
    def closed(request):
        raise httpx.ConnectError("refused")

    for handler, message in [
        (closed, "沒有開啟"),
        (lambda r: httpx.Response(403), "尚未允許"),
        (lambda r: httpx.Response(200), "需要 Zotero 10"),
    ]:
        with client_for(tmp_path, handler) as z, pytest.raises(ZoteroError, match=message):
            z.save(PAPER)


def test_item_type_follows_publication_status():
    assert to_item(PAPER)["itemType"] == "preprint"
    assert to_item(PAPER)["creators"][1:] == [
        {"creatorType": "author", "lastName": "Turing", "firstName": "Alan"},
        {"creatorType": "author", "name": "OpenAI"},
    ]
    published = PAPER.model_copy(update={"pub_status": PubStatus.PUBLISHED, "venue": "ACL 2026"})
    assert to_item(published)["itemType"] == "conferencePaper"
    journal = published.model_copy(update={"venue": "ACM Transactions on Information Systems"})
    assert to_item(journal)["itemType"] == "journalArticle"
    claimed = published.model_copy(update={"pub_status": PubStatus.CLAIMED})
    assert to_item(claimed)["itemType"] == "preprint"


def test_ris(client, db):
    seed_demo(db)
    text = to_ris([PAPER])
    assert text.startswith("TY  - UNPD\r\nTI  - Robust RAG\r\nAU  - Lovelace, Ada")
    assert text.rstrip().endswith("ER  -")
    client.post("/api/papers/2/feedback", json={"context": "weekly", "worth_reading": True})
    exported = client.get("/worth-reading.ris")
    assert exported.text.count("TY  - ") == 1 and "Budgeted" in exported.text
    assert client.get("/papers/1.ris").status_code == 200
    assert client.get("/papers/999.ris").status_code == 404


def test_page_reports_when_zotero_is_closed(client, db):
    seed_demo(db)
    client.app.state.zotero_url = "http://127.0.0.1:1"
    response = client.post("/api/papers/1/zotero", json={})
    assert response.status_code == 503 and "Zotero" in response.json()["detail"]
