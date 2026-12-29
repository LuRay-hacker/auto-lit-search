"""本地向量。每篇論文只算一次，存進 embeddings。"""

from __future__ import annotations

from collections.abc import Iterable

import httpx
import numpy as np

from autolit.core import Database, Settings, activity, get_papers
from autolit.ranking.errors import EmbeddingError

_BATCH = 32
_TASK = "Given a research topic, retrieve papers that study this topic"


def embed(settings: Settings, texts: list[str]) -> np.ndarray:
    """回傳已正規化的 float32 矩陣，每列對應一段文字。"""
    url = settings.embedding.base_url.rstrip("/") + "/api/embed"
    model = settings.embedding.model
    try:
        response = httpx.post(url, json={"model": model, "input": texts}, timeout=300)
        if response.status_code == 404:
            raise EmbeddingError(f"缺少向量模型，請先執行：ollama pull {model}")
        response.raise_for_status()
        matrix = np.asarray(response.json()["embeddings"], dtype=np.float32)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise EmbeddingError(f"無法計算向量，請確認 Ollama 已啟動：{exc}") from exc
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) if matrix.ndim == 2 else None
    if norms is None or len(matrix) != len(texts) or not np.all(norms > 0):
        raise EmbeddingError("Ollama 回傳的向量數量或內容不正確")
    return matrix / norms


def paper_vectors(
    db: Database, settings: Settings, paper_ids: Iterable[int]
) -> dict[int, np.ndarray]:
    """取得論文向量，缺少的才計算。每批各自存檔，中斷後不必重算。"""
    ids = list(paper_ids)
    model = settings.embedding.model
    stored = {
        row["paper_id"]: np.frombuffer(row["vector"], dtype=np.float32)
        for row in db.all("SELECT paper_id, vector FROM embeddings WHERE model = ?", (model,))
    }
    missing = get_papers(db, [pid for pid in ids if pid not in stored])
    for start in range(0, len(missing), _BATCH):
        batch = missing[start : start + _BATCH]
        matrix = embed(settings, [f"{p.title}\n{p.abstract or ''}" for p in batch])
        with db.tx():
            for paper, vector in zip(batch, matrix, strict=True):
                db.execute(
                    "INSERT OR REPLACE INTO embeddings (paper_id, model, vector) VALUES (?, ?, ?)",
                    (paper.id, model, vector.tobytes()),
                )
                stored[paper.id] = vector
        activity.record(
            settings.data_dir / "activity",
            "embed",
            model=model,
            done=start + len(batch),
            total=len(missing),
        )
    return {pid: stored[pid] for pid in ids if pid in stored}


def topic_similarity(
    settings: Settings, vectors: dict[int, np.ndarray], terms: list[str]
) -> tuple[dict[int, float], dict[int, str]]:
    """回傳與主題的相似度，以及每篇最接近的子題。相似度由整體描述與該子題各占一半。"""
    if not vectors:
        return {}, {}
    queries = [settings.topics.description, *terms]
    topics = embed(settings, [f"Instruct: {_TASK}\nQuery:{q}" for q in queries])
    activity.save_topic(
        settings.data_dir / "activity",
        model=settings.embedding.model,
        description=settings.topics.description,
        terms=terms,
        vectors=topics,
    )
    scores = np.stack(list(vectors.values())) @ topics.T
    best = scores[:, 1:].argmax(axis=1)
    blended = (scores[:, 0] + scores[:, 1:].max(axis=1)) / 2
    nearest = [terms[i] for i in best]
    return dict(zip(vectors, blended.tolist(), strict=True)), dict(
        zip(vectors, nearest, strict=True)
    )
