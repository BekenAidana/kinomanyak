"""Epic+: векторный поиск (bge-m3 через Ollama) поверх TF-IDF, с запасным путём (DECISIONS №26)."""

from __future__ import annotations

import numpy as np
import pytest

import kino
from test_big import BIG


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    kino._INDEX.clear()
    kino._QUERY_VECTORS.clear()
    yield
    kino._INDEX.clear()
    kino._QUERY_VECTORS.clear()


def fake_vectors(monkeypatch, films, near_id, calls=None):
    """Векторы: у фильма near_id — тот же, что у запроса, у остальных — перпендикулярный."""
    ids = [str(f["id"]) for f in films]
    matrix = np.zeros((len(ids), 2), dtype=np.float32)
    matrix[:, 1] = 1.0
    matrix[ids.index(near_id)] = [1.0, 0.0]
    monkeypatch.setattr(kino, "film_vectors", lambda: (dict(zip(ids, range(len(ids)))), matrix))

    def embed(texts):
        if calls is not None:
            calls.append(texts)
        return np.array([[1.0, 0.0]] * len(texts), dtype=np.float32)

    monkeypatch.setattr(kino, "embed", embed)


def test_vectors_lift_film_with_close_meaning(monkeypatch):
    # «Длинная сага» по словам с запросом не совпадает, по смыслу — ближе всех
    fake_vectors(monkeypatch, BIG, "b43")
    assert "b43" in kino.candidates("хочу выплакаться", BIG, k=5)


def test_without_ollama_falls_back_to_tfidf(monkeypatch):
    ids = [str(f["id"]) for f in BIG]
    monkeypatch.setattr(kino, "film_vectors",
                        lambda: ({i: n for n, i in enumerate(ids)}, np.eye(len(ids), dtype=np.float32)))

    def down(texts):
        raise OSError("connection refused")

    monkeypatch.setattr(kino, "embed", down)
    with_fallback = kino.candidates("фильм про космос", BIG, k=5)
    monkeypatch.setattr(kino, "film_vectors", lambda: None)
    assert with_fallback == kino.candidates("фильм про космос", BIG, k=5)


def test_catalog_without_vectors_makes_no_network_call(monkeypatch):
    # случайный каталог автопроверки: ни у одного фильма нет вектора — Ollama не трогаем
    calls = []
    monkeypatch.setattr(kino, "film_vectors", lambda: ({"other": 0}, np.ones((1, 2), np.float32)))
    monkeypatch.setattr(kino, "embed", lambda texts: calls.append(texts) or None)
    kino.candidates("драма", BIG, k=5)
    assert calls == []


def test_filters_still_apply_with_vectors(monkeypatch):
    fake_vectors(monkeypatch, BIG, "b43")  # b43 — 200 минут
    found = kino.candidates("выплакаться", BIG, k=5, filters=kino.Filters(max_minutes=120))
    assert "b43" not in found
    assert all(next(f for f in BIG if f["id"] == i)["minutes"] <= 120 for i in found)


def test_subset_of_catalog_uses_vectors_by_id(monkeypatch):
    # бот убирает показанные фильмы: каталог короче, векторы ищутся по id, а не по позиции
    fake_vectors(monkeypatch, BIG, "b43")
    subset = [f for f in BIG if f["id"] not in {"b0", "b1", "b2"}]
    assert "b43" in kino.candidates("выплакаться", subset, k=5)


def test_query_vector_is_cached(monkeypatch):
    calls = []
    fake_vectors(monkeypatch, BIG, "b43", calls)
    kino.candidates("выплакаться", BIG, k=5)
    kino.candidates("выплакаться", BIG, k=5)
    assert len(calls) == 1


def test_vectors_can_be_switched_off(monkeypatch):
    calls = []
    fake_vectors(monkeypatch, BIG, "b43", calls)
    monkeypatch.setenv("KINO_VECTORS", "0")
    kino.candidates("выплакаться", BIG, k=5)
    assert calls == []
