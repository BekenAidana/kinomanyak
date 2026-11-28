"""Legendary: разговор с ботом без Telegram (SPEC 15.2).

Модель по-прежнему только выбирает фильмы (pick_big). Всё, что относится к разговору,
делает код: задаёт уточняющий вопрос, помнит показанные и исключённые фильмы
и убирает их из каталога ДО вызова модели — контракт pick_big не меняется.
"""

from __future__ import annotations

import contextlib
import io
import re
from typing import Any, Callable

GREETING = ("Привет! Я подбираю фильмы из каталога. Напишите, что хочется посмотреть, "
            "например: «комедия до двух часов» или «қазақша тарихи кино».\n"
            "«ещё» — другие фильмы по тому же запросу; «уже смотрел Брат» — больше его не покажу; "
            "/new — начать заново.")

CLARIFY_QUESTION = ("Уточните, что хочется посмотреть: жанр, настроение, длительность или фильм, "
                    "на который похоже? Например: «комедия до двух часов».")
NO_CONDITIONS = "Условия: нет"  # так pick_big печатает пустые условия (kino.describe)

MORE_WORDS = {"еще", "тағы", "тагы", "more"}
MORE_FILLER = {"давай", "пожалуйста", "please", "покажи", "варианты", "вариантов", "фильмы",
               "фильмов", "что-нибудь", "что-то", "бер", "көрсет"}
# «уже смотрел X», «видела X», «already watched X» — до запятой или конца сообщения
WATCHED = re.compile(
    r"(?:уже\s+)?(?:по)?(?:смотрел|видел)[аи]?\s+(?P<a>[^,.;!?]+)"
    r"|(?:already\s+(?:watched|seen)|have\s+(?:already\s+)?(?:watched|seen))\s+(?P<b>[^,.;!?]+)"
    r"|(?P<c>[^,.;!?]+?)\s+(?:фильмін\s+)?көрдім", re.IGNORECASE)


def plain(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[«»\"'“”„]", "", text)
    return re.sub(r"\s+", " ", text).strip(" .,!?;:")


class Session:
    """Один разговор (один чат Telegram)."""

    def __init__(self, films: list[dict[str, Any]], flow: Callable, client: Any, model: str):
        self.films = films
        self.flow = flow
        self.client = client
        self.model = model
        self.reset()

    def reset(self) -> None:
        self.shown: set[str] = set()      # показаны в этом разговоре — «ещё» их не повторит
        self.excluded: set[str] = set()   # «уже смотрел» — до конца разговора
        self.last_query: str | None = None

    # --- разбор сообщения кодом ---
    def is_more(self, text: str) -> bool:
        words = set(plain(text).split())
        return bool(words & MORE_WORDS) and words <= MORE_WORDS | MORE_FILLER

    def find_titles(self, name: str) -> list[str]:
        wanted = plain(name)
        return [str(f["id"]) for f in self.films
                if wanted in {plain(f.get("title") or ""), plain(f.get("title_en") or "")}]

    def watched(self, text: str) -> tuple[list[str], list[str], str]:
        """→ (найденные id, ненайденные названия, остаток сообщения как запрос)."""
        found, unknown = [], []
        rest = text
        for m in WATCHED.finditer(text):
            name = next(g for g in m.groups() if g)
            ids = self.find_titles(name)
            if ids:
                found += ids
            else:
                unknown.append(name.strip())
            rest = rest.replace(m.group(0), " ")
        rest = re.sub(r"^\W+|\W+$", "", re.sub(r"\s+", " ", rest))
        return found, unknown, rest

    # --- ответ ---
    def handle(self, text: str) -> str:
        text = text.strip()
        if text in {"/start", "/new"}:
            self.reset()
            return GREETING
        if self.is_more(text):
            if not self.last_query:
                return "Сначала напишите запрос — например, «драма до двух часов»."
            return self.ask(self.last_query, more=True)

        found, unknown, rest = self.watched(text)
        notes = []
        if found:
            self.excluded.update(found)
            titles = [f["title"] for f in self.films if str(f["id"]) in found]
            notes.append("Понял, больше не покажу: " + ", ".join(f"«{t}»" for t in titles) + ".")
        if unknown:
            notes.append("Не нашёл в каталоге: " + ", ".join(f"«{t}»" for t in unknown)
                         + " — ничего не исключаю.")
        if notes and not rest:
            return "\n".join(notes)
        query = rest if notes else text
        answer = self.ask(query)
        return "\n".join(notes + [answer]) if notes else answer

    def ask(self, query: str, more: bool = False) -> str:
        hidden = self.excluded | (self.shown if more else set())
        films = [f for f in self.films if str(f["id"]) not in hidden]
        if not films:
            return "Больше фильмов нет: всё подходящее уже показано или исключено."
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                outcome, ids = self.flow(self.client, self.model, query, films)
        except Exception as error:  # noqa: BLE001 — бот не падает (L-14)
            return f"Произошла ошибка, попробуйте ещё раз: {type(error).__name__}"
        self.last_query = query
        printed = buffer.getvalue()
        if outcome == "no_match" and not more and NO_CONDITIONS in printed.splitlines():
            # L-6a: на 1510 фильмах «ничего» без единого условия = запрос не понят — спрашиваем;
            # ответ на вопрос — новый запрос сам по себе (L-6): в этом запросе брать нечего
            return CLARIFY_QUESTION
        if outcome == "ok":
            self.shown.update(str(i) for i in ids)
        lines = [x for x in printed.splitlines() if not x.startswith("Модель ")]
        reply = "\n".join(lines).strip()
        if outcome == "no_match" and more:
            reply = "Больше подходящих фильмов нет. " + reply
        return reply or "Ничего не нашлось."
