"""Векторы описаний films_big.json для смыслового поиска в candidates (DECISIONS №26).

uv run build_vectors.py   — нужна Ollama с моделью-эмбеддингом: ollama pull bge-m3

bge-m3 — многоязычная модель-эмбеддинг (понимает русский, казахский, английский): текст она не
пишет, только превращает его в 1024 числа, близкие у текстов с похожим смыслом. Векторы фильмов
считаются один раз и лежат в films_big_vectors.npz (float16); при запросе считается только вектор
запроса. Без файла или без Ollama candidates работает как раньше — только TF-IDF.
"""

from __future__ import annotations

import sys
import time

import numpy as np

import kino

BATCH = 32


def film_text(film: dict) -> str:
    """Для смысла: название (оба), жанры и описание; страны и языки проверяют фильтры."""
    titles = " / ".join(x for x in [film["title"], film.get("title_en")] if x)
    return f"{titles}. {', '.join(film.get('genres', []))}. {film.get('description', '')}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    films = kino.load_films(kino.FILMS_BIG_PATH)
    texts = [film_text(f) for f in films]
    started = time.time()
    parts = []
    for start in range(0, len(texts), BATCH):
        parts.append(kino.embed(texts[start:start + BATCH]))
        print(f"\r{min(start + BATCH, len(texts))}/{len(texts)}", end="", flush=True)
    vectors = np.vstack(parts).astype(np.float16)
    np.savez_compressed(kino.VECTORS_PATH, ids=np.array([str(f["id"]) for f in films]),
                        vectors=vectors, model=np.array(kino.EMBED_MODEL))
    print(f"\n{len(films)} фильмов, вектор {vectors.shape[1]} чисел, {time.time() - started:.0f} с, "
          f"файл {kino.VECTORS_PATH.stat().st_size / 1e6:.1f} МБ")


if __name__ == "__main__":
    main()
