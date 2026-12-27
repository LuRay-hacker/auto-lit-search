"""透過 Zotero 的本機 API 新增論文。只新增，不修改或刪除既有資料。

寫入前 Zotero 會自己跳出授權視窗，由使用者決定。使用者選「一律允許」時，
金鑰存在 data/zotero.json；只允許一次的金鑰用完即失效，不保存。
"""

from __future__ import annotations

import json
import secrets
import threading
from pathlib import Path
from typing import Any

import httpx

from autolit.core import Paper
from autolit.core.text import normalize_doi, title_key
from autolit.web.ris import kind, split_name

BASE_URL = "http://127.0.0.1:23119"
APP_NAME = "論文推薦"
AUTHORIZE_SECONDS = 300
# 同一時間只處理一篇，避免重複新增或同時跳出多個授權視窗。
_LOCK = threading.Lock()


class ZoteroError(RuntimeError):
    """無法使用 Zotero。訊息會直接顯示給使用者。"""


def to_item(paper: Paper) -> dict[str, Any]:
    form = kind(paper)
    creators = []
    for author in paper.authors:
        last, first = split_name(author)
        name = {"lastName": last, "firstName": first} if first else {"name": last}
        creators.append({"creatorType": "author", **name})
    item: dict[str, Any] = {
        "title": paper.title,
        "creators": creators,
        "abstractNote": paper.abstract or "",
        "date": str(paper.published_at or paper.year or ""),
        "url": paper.landing_url or "",
        "DOI": paper.doi or "",
        "tags": [{"tag": APP_NAME}],
    }
    arxiv = f"arXiv:{paper.arxiv_id}" if paper.arxiv_id else ""
    if form == "preprint":
        item |= {
            "itemType": "preprint",
            "repository": "arXiv" if arxiv else "",
            "archiveID": arxiv,
        }
    elif form == "journal":
        item |= {"itemType": "journalArticle", "publicationTitle": paper.venue, "extra": arxiv}
    else:
        item |= {"itemType": "conferencePaper", "proceedingsTitle": paper.venue, "extra": arxiv}
    return item


class Zotero:
    def __init__(
        self, data_dir: Path, base_url: str = BASE_URL, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.key_file = data_dir / "zotero.json"
        # 只連本機，不經過系統設定的代理伺服器。
        self.http = httpx.Client(
            base_url=base_url, timeout=10, trust_env=False, transport=transport
        )

    def __enter__(self) -> Zotero:
        return self

    def __exit__(self, *_: object) -> None:
        self.http.close()

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self.http.request(method, url, **kwargs)
        except httpx.ConnectError as exc:
            raise ZoteroError("Zotero 沒有開啟。請先開啟 Zotero 再試一次") from exc
        except httpx.TimeoutException as exc:
            raise ZoteroError("Zotero 沒有回應。請確認是否有視窗在等你選擇，再試一次") from exc
        except httpx.HTTPError as exc:
            raise ZoteroError("和 Zotero 的連線中斷，請再試一次") from exc
        return response

    def server_id(self) -> str:
        response = self._request("GET", "/api/")
        if response.status_code == 403:
            raise ZoteroError(
                "Zotero 尚未允許其他程式連線。請到 Zotero 的「設定 → 進階」開啟"
                "「允許此電腦上的其他應用程式與 Zotero 通訊」"
            )
        server = response.headers.get("Zotero-Server-ID")
        if response.status_code != 200 or not server:
            raise ZoteroError("這個版本的 Zotero 不支援直接存入，需要 Zotero 10 以上")
        return server

    def find(self, paper: Paper) -> str | None:
        """在「我的文獻庫」找同一篇論文，回傳項目編號。"""
        words = "".join(c if c.isalnum() else " " for c in paper.title).split()
        response = self._request(
            "GET",
            "/api/users/0/items",
            params={
                "q": " ".join(words[:8]),
                "qmode": "titleCreatorYear",
                "itemType": "-attachment",
            },
        )
        if response.status_code != 200:
            raise ZoteroError(f"無法查詢 Zotero（代碼 {response.status_code}）")
        for item in response.json():
            data = item["data"]
            same_doi = paper.doi and normalize_doi(data.get("DOI")) == paper.doi
            if same_doi or title_key(data.get("title") or "") == title_key(paper.title):
                return item["key"]
        return None

    def save(self, paper: Paper) -> tuple[str, bool]:
        """回傳（項目編號, 是否新增）。已經有同一篇時不重複新增。"""
        with _LOCK:
            server = self.server_id()
            if found := self.find(paper):
                return found, False
            stored = self._load_key(server)
            response = self._post(paper, server, stored or self._authorize(server))
            if response.status_code == 401 and stored:
                # 使用者在 Zotero 清除了授權，重新詢問一次。
                self.key_file.unlink(missing_ok=True)
                response = self._post(paper, server, self._authorize(server))
            if response.status_code != 200:
                raise ZoteroError(f"Zotero 沒有接受這篇論文（代碼 {response.status_code}）")
            result = response.json()
            if "0" not in result.get("successful", {}):
                message = result.get("failed", {}).get("0", {}).get("message", "原因不明")
                raise ZoteroError(f"Zotero 沒有接受這篇論文：{message}")
            return result["successful"]["0"]["key"], True

    def _post(self, paper: Paper, server: str, key: str) -> httpx.Response:
        return self._request(
            "POST",
            "/api/users/0/items",
            json=[to_item(paper)],
            headers={
                "Zotero-Server-ID": server,
                "Zotero-API-Key": key,
                "Zotero-Write-Token": secrets.token_hex(16),
            },
        )

    def _authorize(self, server: str) -> str:
        response = self._request(
            "POST",
            "/api/local/authorize",
            json={"appName": APP_NAME},
            headers={"Zotero-Server-ID": server},
            timeout=AUTHORIZE_SECONDS,
        )
        if response.status_code == 403:
            raise ZoteroError("你在 Zotero 選擇了拒絕，因此沒有存入")
        if response.status_code == 429:
            raise ZoteroError("短時間內詢問太多次，請一分鐘後再試")
        if response.status_code != 200:
            raise ZoteroError(f"無法取得 Zotero 授權（代碼 {response.status_code}）")
        answer = response.json()
        if answer["remember"]:
            self.key_file.write_text(
                json.dumps({"server": server, "key": answer["key"]}), encoding="utf-8"
            )
        return answer["key"]

    def _load_key(self, server: str) -> str | None:
        try:
            saved = json.loads(self.key_file.read_text(encoding="utf-8"))
            return saved["key"] if saved["server"] == server else None
        except (OSError, ValueError, KeyError, TypeError):
            return None
