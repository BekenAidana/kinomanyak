"""Legendary: разговор с ботом без Telegram (SPEC 15.2).

Модель по-прежнему только выбирает фильмы (pick_big). Всё, что относится к разговору,
делает код: задаёт уточняющий вопрос, помнит показанные и исключённые фильмы
и убирает их из каталога ДО вызова модели — контракт pick_big не меняется.
Профиль чата (просмотренные, избранное и стиль, SPEC 15.5–15.6) переживает /new и перезапуск бота.
Стиль меняет только фразы кода (styles.py), а не то, что уходит модели.
"""

from __future__ import annotations

import contextlib
import io
import random
import re
from typing import Any, Callable

import styles

GREETING = (
    "🎬 Привет! Я Киноманьяк — подбираю фильмы из каталога.\n"
    "\n"
    "Напишите, что хочется посмотреть, например:\n"
    "• комедия до двух часов\n"
    "• қазақша тарихи кино\n"
    "• хочу выплакаться\n"
    "\n"
    "Что ещё понимаю:\n"
    "🔁 «ещё» — другие фильмы по тому же запросу\n"
    "🙈 «уже смотрел Брат» — больше его не покажу\n"
    "⭐ «в избранное 2» или «в избранное Брат» — сохранить фильм\n"
    "↩️ «убери Брат из просмотренных» — вернуть в подбор\n"
    "\n"
    "Команды:\n"
    "/watched — что вы смотрели\n"
    "/favorites — избранное\n"
    "/style — выбрать стиль ответа\n"
    "/new — начать заново"
)

CLARIFY_QUESTION = styles.BASE["clarify"]
NO_CONDITIONS = "Условия: нет"  # так pick_big печатает пустые условия (kino.describe)

MORE_WORDS = {"еще", "тағы", "тагы", "more"}
MORE_FILLER = {"давай", "пожалуйста", "please", "покажи", "варианты", "вариантов", "фильмы",
               "фильмов", "что-нибудь", "что-то", "бер", "көрсет"}
# «уже смотрел X», «видела X», «already watched X» — до запятой или конца сообщения
# «не смотрела X» — не «смотрела» (L-8e); «X я смотрела» в конце фразы — только известное название (L-8d)
WATCHED = re.compile(
    r"(?<![нН]е\s)(?:уже\s+)?(?:по)?(?:смотрел|видел)[аи]?\s+(?P<a>[^,.;!?]+)"
    r"|(?:already\s+(?:watched|seen)|have\s+(?:already\s+)?(?:watched|seen))\s+(?P<b>[^,.;!?]+)"
    r"|(?P<c>[^,.;!?]+?)\s+(?:фильмін\s+)?көрдім"
    r"|(?P<d>[^,.;!?]+?)\s+(?:(?:я|мы|уже|тоже)\s+)*(?:по)?(?:смотрел|видел)[аи]?(?=\s*(?:[,.;!?]|$))",
    re.IGNORECASE)
AND = re.compile(r"\s+и\s+", re.IGNORECASE)  # «Брат и Начало», «Том и Джерри и Аватар» (L-8d)


SHOW_WATCHED = {"/watched", "что я смотрел", "что я смотрела", "что я уже смотрел", "что я уже смотрела",
                "что смотрел", "что смотрела", "покажи что я смотрел", "покажи что я смотрела",
                "просмотренные", "мои просмотренные", "покажи просмотренные", "список просмотренных", "watched"}
SHOW_FAVORITES = {"/favorites", "избранное", "мое избранное", "мои избранные", "покажи избранное",
                  "список избранного", "таңдаулылар", "favorites"}
# «я», «уже», «кстати» рядом с «смотрела X» — не запрос (L-8a)
FILLER = re.compile(r"^(?:\W*\b(?:я|мы|уже|тоже|а|ну|кстати|и)\b)+\W*", re.IGNORECASE)
ENDING = "аеиоуыэюяйь"  # окончание в другом падеже: «Брата», «Матрицу», «Зелёную милю» (L-8b)
FAVORITE = [re.compile(p) for p in (
    r"^(?:добавь\s+)?(?:в\s+)?избранн(?:ое|ые)\s+(?P<x>.+)$",
    r"^(?:добавь\s+)?(?P<x>.+?)\s+(?:добавь\s+)?(?:в\s+)?избранн(?:ое|ые)$",  # «X добавь избранное»
    r"^таңдаулыға\s+(?:қос\s+)?(?P<x>.+)$",
    r"^add\s+(?P<x>.+?)\s+to\s+favou?rites$",
)]
REMOVE = re.compile(r"^(?:убери|удали|remove)\s+(?P<x>.+?)\s+(?:из|from)\s+"
                    r"(?P<list>просмотренных|избранного|watched|favou?rites)$")


def plain(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[«»\"'“”„]", "", text)
    return re.sub(r"\s+", " ", text).strip(" .,!?;:")


def stems(text: str) -> list[str]:
    """Слова без окончания: «брата» и «брат» → «брат». Основа — не короче трёх букв."""
    out = []
    for word in plain(text).split():
        for _ in range(2):
            if len(word) > 3 and word[-1] in ENDING:
                word = word[:-1]
        out.append(word)
    return out


class Session:
    """Один разговор (один чат Telegram)."""

    def __init__(self, films: list[dict[str, Any]], flow: Callable, client: Any, model: str,
                 profile: dict[str, list[str]] | None = None, save: Callable[[], None] | None = None,
                 rng: random.Random | None = None):
        self.films = films
        self.flow = flow
        self.client = client
        self.model = model
        # профиль чата: «смотрел» и «избранное» — переживает /new; save пишет profiles.json (L-19)
        self.profile = profile if profile is not None else {}
        for name in ("watched", "favorites"):
            self.profile.setdefault(name, [])
        self.save = save or (lambda: None)
        self.buttons: list[tuple[str, str]] | None = None  # кнопки к последнему ответу (L-25)
        self.rng = rng or random.Random()
        self.last_line: dict[str, str] = {}  # последняя реплика стиля по событию — не повторять подряд
        self.reset()

    def reset(self) -> None:
        self.shown: set[str] = set()      # показаны в этом разговоре — «ещё» их не повторит
        self.last_ids: list[str] = []     # фильмы последнего ответа — для «в избранное 2»
        self.last_query: str | None = None

    def base(self, event: str, **values: str) -> str:
        """Полезный текст события — одинаковый во всех стилях."""
        return styles.BASE[event].format(**values)

    def styled(self, text: str, event: str) -> str:
        """Реплика стиля в конце ответа: случайная из пяти, не та, что была в прошлый раз (L-26)."""
        options = styles.lines(self.profile.get("style"), event)
        if not options:
            return text
        fresh = [x for x in options if x != self.last_line.get(event)] or options
        line = self.rng.choice(fresh)
        self.last_line[event] = line
        return f"{text}\n\n{line}"

    def style(self, words: str) -> str | None:
        """/style → кнопки стилей (L-25). Слово стиля без команды — обычный запрос."""
        if words != "/style":
            return None
        self.buttons = styles.BUTTONS
        return styles.MENU

    def press(self, data: str) -> str | None:
        """Нажата кнопка: data = «style:<ключ>» → выбрать стиль (L-25)."""
        key = data.removeprefix(styles.CALLBACK)
        if not data.startswith(styles.CALLBACK) or key not in styles.STYLES:
            return None
        self.profile["style"] = key
        self.save()
        return styles.STYLES[key]["chosen"]

    @property
    def excluded(self) -> set[str]:
        return set(self.profile["watched"])  # «уже смотрел» — во всех разговорах чата (L-20)

    # --- разбор сообщения кодом ---
    def is_more(self, text: str) -> bool:
        words = set(plain(text).split())
        return bool(words & MORE_WORDS) and words <= MORE_WORDS | MORE_FILLER

    def find_titles(self, name: str) -> list[str]:
        wanted = plain(name)
        exact = [str(f["id"]) for f in self.films
                 if wanted in {plain(f.get("title") or ""), plain(f.get("title_en") or "")}]
        if exact or not wanted:
            return exact
        # другой падеж: подходит одно название — его фильмы (ремейки «Дюна» — как точное);
        # два разных названия — не угадываем (L-8b)
        close = [f for f in self.films if stems(name) == stems(f.get("title") or "")]
        titles = {plain(f["title"]) for f in close}
        return [str(f["id"]) for f in close] if len(titles) == 1 else []

    def titles(self, ids: list[str]) -> list[str]:
        known = {str(f["id"]): f for f in self.films}
        return [f"{known[i]['title']} ({known[i].get('year')})" for i in ids if i in known]

    def add(self, name: str, ids: list[str]) -> None:
        for i in ids:
            if i not in self.profile[name]:
                self.profile[name].append(i)
        self.save()

    def show_list(self, name: str) -> str:
        header = "Вы смотрели" if name == "watched" else "Избранное"
        lines = self.titles(self.profile[name])
        if not lines:
            return f"{header}: список пуст."
        return f"{header}:\n" + "\n".join(f"{n}. {x}" for n, x in enumerate(lines, 1))

    def favorite(self, target: str) -> str:
        target = target.strip()
        if target.isdigit():
            n = int(target)
            if not 1 <= n <= len(self.last_ids):
                return f"Фильма под номером {n} нет в последнем ответе."
            ids = [self.last_ids[n - 1]]
        else:
            ids = self.find_titles(target)
            if not ids:
                return f"Не нашёл в каталоге: «{target}» — ничего не добавляю."
        self.add("favorites", ids)
        return self.styled(self.base("favorite", titles=", ".join(f"«{x}»" for x in self.titles(ids))), "favorite")

    def remove(self, target: str, name: str) -> str:
        ids = [i for i in self.find_titles(target) if i in self.profile[name]]
        if not ids:
            where = "списке просмотренных" if name == "watched" else "избранном"
            return f"«{target.strip()}» нет в {where}."
        self.profile[name] = [i for i in self.profile[name] if i not in ids]
        self.save()
        source = "просмотренных" if name == "watched" else "избранного"
        return f"Убрал из {source}: " + ", ".join(f"«{x}»" for x in self.titles(ids)) + "."

    def command(self, text: str) -> str | None:
        """Профиль: списки, «в избранное», «убери из …» — код, без модели (L-21 – L-23)."""
        words = plain(text)
        if words.startswith("/"):
            head, _, rest = words.partition(" ")
            words = (head.split("@", 1)[0] + " " + rest).strip()  # /watched@kinomanyak_bot
        chosen = self.style(words)
        if chosen is not None:
            return chosen
        if words in SHOW_WATCHED:
            return self.show_list("watched")
        if words in SHOW_FAVORITES:
            return self.show_list("favorites")
        m = REMOVE.match(words)
        if m:
            name = "watched" if m["list"] in {"просмотренных", "watched"} else "favorites"
            return self.remove(m["x"], name)
        if words in {"в избранное", "в избранные", "добавь в избранное", "добавь в избранные"}:
            return "Какой фильм добавить? Напишите номер из ответа или название: «в избранное 2»."
        for pattern in FAVORITE:
            m = pattern.match(words)
            if m:
                return self.favorite(m["x"])
        return None

    def split_titles(self, name: str) -> tuple[list[str], list[str], list[int]]:
        """«Том и Джерри и Аватар» → id: сначала целиком, потом самые длинные части (L-8d).
        Номер — фильм из последнего ответа (L-8c). → (id, ненайденные, номера не из ответа)."""
        parts = AND.split(name)
        ids, missing, numbers = [], [], []
        i = 0
        while i < len(parts):
            if parts[i].strip().isdigit():
                n = int(parts[i])
                if 1 <= n <= len(self.last_ids):
                    ids.append(self.last_ids[n - 1])
                else:
                    numbers.append(n)
                i += 1
                continue
            for j in range(len(parts), i, -1):
                if got := self.find_titles(" и ".join(parts[i:j])):
                    ids += [x for x in got if x not in ids]
                    i = j
                    break
            else:
                missing.append(parts[i].strip())
                i += 1
        return ids, missing, numbers

    def watched(self, text: str) -> tuple[list[str], list[str], list[int], str]:
        """→ (найденные id, ненайденные названия, номера не из последнего ответа, остаток как запрос)."""
        found, unknown, bad_numbers = [], [], []
        rest = text
        for m in WATCHED.finditer(text):
            name = next(g for g in m.groups() if g).strip()
            ids, missing, numbers = self.split_titles(name)
            if m["d"] and (missing or numbers or not ids or plain(name).split()[-1] == "не"):
                continue  # «фильм, который я не смотрела» — обычный запрос (L-8d, L-8e)
            found += ids
            unknown += missing
            bad_numbers += numbers
            rest = rest.replace(m.group(0), " ")
        rest = re.sub(r"^\W+|\W+$", "", re.sub(r"\s+", " ", rest))
        rest = FILLER.sub("", rest) if WATCHED.search(text) else rest
        return found, unknown, bad_numbers, rest

    # --- ответ ---
    def handle(self, text: str) -> str:
        self.buttons = None
        text = text.strip()
        if text in {"/start", "/new"}:
            self.reset()
            return GREETING
        answer = self.command(text)
        if answer is not None:
            return answer
        if self.is_more(text):
            if not self.last_query:
                return "Сначала напишите запрос — например, «драма до двух часов»."
            return self.ask(self.last_query, more=True)

        found, unknown, bad_numbers, rest = self.watched(text)
        notes = [f"Фильма под номером {n} нет в последнем ответе." for n in bad_numbers]
        if found:
            self.add("watched", found)
            titles = self.titles(found)  # с годом: «Дюна (2021)», «Дюна (1984)»
            notes.append(self.base("watched", titles=", ".join(f"«{t}»" for t in titles)))
        if unknown:
            notes.append("Не нашёл в каталоге: " + ", ".join(f"«{t}»" for t in unknown)
                         + " — ничего не исключаю.")
        if notes and not rest:
            text = "\n".join(notes)
            return self.styled(text, "watched") if found else text
        # с запросом в том же сообщении реплика одна — после фильмов, не дважды
        query = rest if notes else text
        answer = self.ask(query)
        return "\n".join(notes + [answer]) if notes else answer

    def ask(self, query: str, more: bool = False) -> str:
        hidden = self.excluded | (self.shown if more else set())
        films = [f for f in self.films if str(f["id"]) not in hidden]
        if not films:
            return self.styled(self.base("all_seen"), "all_seen")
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
            return self.styled(self.base("clarify"), "clarify")
        if outcome == "ok":
            self.shown.update(str(i) for i in ids)
            self.last_ids = [str(i) for i in ids]
        lines = [x for x in printed.splitlines() if not x.startswith("Модель ")]
        reply = "\n".join(lines).strip()
        if outcome == "no_match" and more:
            return self.styled(f"{self.base('more_none')} {reply}".strip(), "more_none")
        if outcome == "ok" and reply:
            return self.styled(reply, "recommendation")  # карточки — как напечатал pick_big (L-26)
        if outcome == "clarify" and reply:
            return self.styled(reply, "clarify")
        return reply or "Ничего не нашлось."
