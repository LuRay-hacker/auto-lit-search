"""雲端產生與電腦取回的離線測試。論文都是虛構的。"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from autolit import sources
from autolit.sources import cloud
from autolit.sources.http import Http, SourceError

NOW = datetime(2026, 12, 27, 6, tzinfo=UTC)
BASE = "https://example.org/data"


def feed(*numbers: str) -> bytes:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{n}v1</id><title>RAG Paper {n}</title>"
        "<published>2026-12-26T00:00:00Z</published><summary>We study retrieval.</summary>"
        '<author><name>Ann Lee</name></author><category term="cs.CL"/></entry>'
        for n in numbers
    )
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
        f"<o:totalResults>{len(numbers)}</o:totalResults>{entries}</feed>"
    ).encode()


@pytest.fixture
def net(monkeypatch, tmp_path):
    """arXiv、OpenAlex 與公開下載網址。downloads 記錄電腦端下載過的檔名。"""

    class Net:
        folder = tmp_path / "release"
        arxiv: object = feed("2612.00001")
        openalex: object = json.dumps({"results": [], "meta": {"count": 0}}).encode()
        queries: list[str] = []
        downloads: list[str] = []

    state = Net()
    state.queries, state.downloads = [], []
    state.folder.mkdir()

    def handler(request: httpx.Request) -> httpx.Response:
        host, name = request.url.host, request.url.path.rpartition("/")[2]
        if host == "example.org":
            state.downloads.append(name)
            path = state.folder / name
            return httpx.Response(200, content=path.read_bytes()) if path.exists() else _missing()
        state.queries.append(host)
        body = state.arxiv if host == "export.arxiv.org" else state.openalex
        return body if isinstance(body, httpx.Response) else httpx.Response(200, content=body)

    original = Http.__init__

    def init(self, cache_dir, **_):
        original(self, cache_dir, transport=httpx.MockTransport(handler), sleep=lambda _: None)

    monkeypatch.setattr(Http, "__init__", init)
    return state


def _missing() -> httpx.Response:
    return httpx.Response(404)


def pull(db, settings, now=NOW):
    return cloud.fetch_cloud(db, settings, base_url=BASE, now=now)


def count(db) -> int:
    return db.one("SELECT count(*) FROM papers")[0]


def test_round_trip_is_repeatable_and_matches_direct_fetch(db, settings, net):
    cloud.export(net.folder, now=NOW)
    first = pull(db, settings)
    assert (first.inserted, first.errors, first.by_source) == (1, {}, {"arxiv": 1})
    before = [dict(r) for r in db.all("SELECT * FROM papers")]
    net.downloads.clear()
    assert pull(db, settings).inserted == 0
    assert net.downloads == ["manifest.json"]
    # 電腦直接抓到同一篇時，不會多一筆，內容也相同。
    direct = sources.fetch(db, settings, sources=["arxiv"])
    assert (direct.inserted, direct.updated) == (0, 0)
    assert [dict(r) for r in db.all("SELECT * FROM papers")] == before


def test_same_day_runs_once(net):
    assert cloud.export(net.folder, now=NOW)
    net.queries.clear()
    assert cloud.export(net.folder, now=NOW + timedelta(hours=4)) is None
    assert net.queries == []


def test_nightly_schedule(net):
    """每晚 17:17 起執行三次（UTC）。只有第一次會抓，延後跨過午夜也不影響下一晚。"""
    night = datetime(2026, 12, 27, 17, 17, tzinfo=UTC)
    hours = [0, 1.5, 3, 24, 25.5, 32, 48, 51]
    ran = [h for h in hours if cloud.export(net.folder, now=night + timedelta(hours=h))]
    assert ran == [0, 24, 48]
    # 前兩次失敗、第三次又延後到隔天 01:17 才成功，下一晚仍照常抓取。
    late = night + timedelta(days=3, hours=8)
    assert cloud.export(net.folder, now=late)
    assert cloud.export(net.folder, now=night + timedelta(days=4))


def test_missed_days_are_caught_up(db, settings, net):
    cloud.export(net.folder, now=NOW)
    pull(db, settings)
    net.arxiv = feed("2612.00001", "2612.00002")
    later = NOW + timedelta(days=20)
    file = cloud.export(net.folder, now=later).files[-1]
    assert file.sources["arxiv"].since == NOW.date() - cloud.OVERLAP
    assert pull(db, settings, later).errors == {}
    assert count(db) == 2


def test_failed_source_is_retried_alone(net):
    net.arxiv = httpx.Response(429, headers={"Retry-After": "9999"})
    first = cloud.export(net.folder, now=NOW).files[-1]
    assert (first.sources["arxiv"].ok, first.sources["openalex"].ok) == (False, True)
    net.arxiv = feed("2612.00001")
    second = cloud.export(net.folder, now=NOW + timedelta(hours=4)).files[-1]
    assert list(second.sources) == ["arxiv"]
    assert second.sources["arxiv"].since == NOW.date() - cloud.FIRST_RUN


def test_total_failure_changes_nothing(net):
    net.arxiv = net.openalex = httpx.Response(429, headers={"Retry-After": "9999"})
    with pytest.raises(SourceError):
        cloud.export(net.folder, now=NOW)
    assert list(net.folder.iterdir()) == []


def test_old_files_expire(net):
    first = cloud.export(net.folder, now=NOW).files[0].name
    later = cloud.export(net.folder, now=NOW + cloud.KEEP + timedelta(days=1))
    assert first not in [f.name for f in later.files]


def test_missing_or_stale_cloud_asks_for_direct_fetch(db, settings, net):
    assert "arxiv" in pull(db, settings).errors
    cloud.export(net.folder, now=NOW)
    assert pull(db, settings).errors == {}
    assert "沒有更新" in pull(db, settings, NOW + timedelta(days=5)).errors["arxiv"]


def test_any_boot_time_gets_the_latest_arxiv_update(db, settings, net):
    """雲端在 17:17 UTC 抓取。arXiv 更新（夏季 04:00 UTC）後，要改由電腦直接抓。"""
    night = datetime(2026, 12, 27, 17, 17, tzinfo=UTC)
    cloud.export(net.folder, now=night)
    assert pull(db, settings, night + timedelta(hours=6)).errors == {}  # 台灣時間 07:17
    late = pull(db, settings, night + timedelta(hours=11))  # 台灣時間 12:17，夏季已更新
    assert list(late.errors) == ["arxiv"]
    assert "最近一次更新" in late.errors["arxiv"]


def test_gap_is_reported_until_direct_fetch_succeeds(db, settings, net):
    cloud.export(net.folder, now=NOW)
    pull(db, settings)
    (net.folder / "manifest.json").unlink()
    later = NOW + timedelta(days=90)
    cloud.export(net.folder, now=later)
    assert "缺了日期" in pull(db, settings, later).errors["arxiv"]
    assert "缺了日期" in pull(db, settings, later).errors["arxiv"]
    # 直接抓取會從缺漏開始的地方補起，不是只抓最近幾天。
    assert sources._State(settings).last_success("arxiv") == NOW.date()
    sources._State(settings).mark("arxiv", later.date())
    assert "arxiv" not in pull(db, settings, later).errors


def test_failed_first_file_is_a_gap_until_it_is_imported(db, settings, net):
    name = cloud.export(net.folder, now=NOW).files[0].name
    good = (net.folder / name).read_bytes()
    (net.folder / name).write_bytes(b"")
    later = NOW + timedelta(days=1)
    cloud.export(net.folder, now=later)
    assert set(pull(db, settings, later).errors) == {name, "arxiv", "openalex"}
    start = NOW.date() - cloud.FIRST_RUN
    assert sources._State(settings).last_success("arxiv") == start
    (net.folder / name).write_bytes(good)
    assert pull(db, settings, later).errors == {}
    assert sources._State(settings).last_success("arxiv") == later.date()


def test_tampered_or_invalid_content_is_rejected(db, settings, net):
    name = cloud.export(net.folder, now=NOW).files[0].name
    good = (net.folder / name).read_bytes()
    (net.folder / name).write_bytes(good + b"{}\n")
    sources._State(settings).mark("arxiv", NOW.date())
    errors = pull(db, settings).errors
    assert "不符" in errors[name]
    assert "arxiv" in errors
    assert count(db) == 0
    (net.folder / name).write_bytes(good)
    assert pull(db, settings).inserted == 1


@pytest.mark.parametrize(
    "change",
    [{"version": 99}, {"files": [{"name": "../x"}]}, {"generated_at": "x"}],
)
def test_unexpected_manifest(db, settings, net, change):
    cloud.export(net.folder, now=NOW)
    path = net.folder / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_bytes()), **change}), encoding="utf-8")
    assert set(pull(db, settings).errors) == set(cloud.SOURCES)
    assert count(db) == 0


def test_export_ignores_personal_settings(net, monkeypatch, tmp_path):
    personal = tmp_path / "personal"
    personal.mkdir()
    (personal / "config.local.yaml").write_text("topics: {core_terms: [secretterm]}", "utf-8")
    monkeypatch.setenv("AUTOLIT_DATA_DIR", str(personal))
    seen = []
    original = sources.fetch
    monkeypatch.setattr(
        sources, "fetch", lambda db, s, **kw: seen.append(s) or original(db, s, **kw)
    )
    cloud.export(net.folder, now=NOW)
    assert all("secretterm" not in s.topics.core_terms and not s.secrets for s in seen)


def test_restored_database_is_filled_again(db, settings, net):
    cloud.export(net.folder, now=NOW)
    assert pull(db, settings).inserted == 1
    # 只換回空白資料庫，data/cache 還是舊的。
    db.execute("DELETE FROM papers")
    db.execute("DELETE FROM imported_files")
    assert pull(db, settings).inserted == 1
