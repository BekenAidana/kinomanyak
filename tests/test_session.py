"""Legendary, SPEC 15.2: разговор без Telegram — уточнение, «ещё», «уже смотрел X» (L-6 – L-12)."""

from __future__ import annotations

import session as sess


def film(i, title, title_en=None):
    return {"id": f"f{i}", "title": title, "title_en": title_en, "year": 2000 + i, "minutes": 100,
            "genres": ["драма"], "countries": ["Россия"], "languages": ["русский"],
            "description": f"Описание {title}."}


FILMS = [film(1, "Брат", "Brother"), film(2, "Брат 2", "Brother 2"), film(3, "Ёлки"),
         film(4, "Начало", "Inception"), film(5, "Стиляги"), film(6, "Левиафан")]


class FakeFlow:
    """Вместо pick_big: запоминает, какой запрос и какой каталог ушли, и выдаёт сценарий."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, client, model, query, films):
        self.calls.append((query, [f["id"] for f in films]))
        outcome, ids = self.answers.pop(0) if self.answers else ("ok", [films[0]["id"]])
        if outcome == "clarify":
            print("Какой жанр?")
        elif outcome == "ok":
            print("Модель m")
            for i in ids:
                print(next(f["title"] for f in films if f["id"] == i))
        else:
            print("Ничего не нашлось")
        return outcome, ids


def make(*answers):
    flow = FakeFlow(*answers)
    return sess.Session(FILMS, flow=flow, client=None, model="m"), flow


def test_answer_after_clarify_is_a_query_by_itself():  # L-6
    s, flow = make(("clarify", []), ("ok", ["f5"]))
    assert "жанр" in s.handle("посоветуй фильм")
    s.handle("комедию")
    assert flow.calls[1][0] == "комедию"  # без «посоветуй фильм» — в нём нечего брать


def test_more_repeats_query_without_shown_films():  # L-7, L-9
    s, flow = make(("ok", ["f1", "f2"]), ("ok", ["f3"]))
    s.handle("драма")
    reply = s.handle("ещё")
    assert flow.calls[1][0] == "драма"
    assert "f1" not in flow.calls[1][1] and "f2" not in flow.calls[1][1]
    assert "Ёлки" in reply


def test_more_variants():
    for word in ["еще", "Ещё!", "тағы", "more", "давай ещё"]:
        s, flow = make(("ok", ["f1"]), ("ok", ["f3"]))
        s.handle("драма")
        s.handle(word)
        assert len(flow.calls) == 2 and flow.calls[1][0] == "драма", word


def test_more_without_query_asks_for_query():
    s, flow = make()
    assert "запрос" in s.handle("ещё").lower() and flow.calls == []


def test_already_watched_excludes_until_end():  # L-8, L-9
    s, flow = make(("ok", ["f3"]), ("ok", ["f4"]))
    reply = s.handle("уже смотрел Брат")
    assert "Брат" in reply and flow.calls == []
    s.handle("драма")
    s.handle("комедия")
    for _, ids in flow.calls:
        assert "f1" not in ids and "f2" in ids  # «Брат 2» — другой фильм


def test_already_watched_variants_and_english_title():
    for text, gone in [("видела Ёлки", "f3"), ("уже смотрела «ёлки»", "f3"),
                       ("already watched Inception", "f4"), ("Левиафан көрдім", "f6")]:
        s, flow = make(("ok", ["f5"]))
        s.handle(text)
        s.handle("драма")
        assert gone not in flow.calls[0][1], text


def test_already_watched_with_query_in_same_message():
    s, flow = make(("ok", ["f4"]))
    s.handle("уже смотрел Брат, посоветуй что-то похожее")
    assert len(flow.calls) == 1
    assert "f1" not in flow.calls[0][1] and "похожее" in flow.calls[0][0]


def test_pronoun_before_watched_is_not_a_query():  # L-8a
    for text in ["я смотрела Брат", "я уже смотрела Брат", "мы тоже видели Брат", "кстати, я смотрел Брат"]:
        s, flow = make()
        reply = s.handle(text)
        assert "Брат" in reply and flow.calls == [], text
    s, flow = make(("ok", ["f5"]))
    s.handle("я смотрела Начало, хочу комедию")
    assert flow.calls[0][0] == "хочу комедию"


def test_title_in_another_case_is_found():  # L-8b
    for text, gone in [("смотрела Брата", "f1"), ("уже видел Левиафана", "f6"), ("я смотрела Ёлок", None),
                       ("смотрел Стилягу", "f5")]:
        s, flow = make(("ok", ["f3"]))
        s.handle(text)
        s.handle("драма")
        ids = flow.calls[0][1]
        if gone:
            assert gone not in ids and len(ids) == len(FILMS) - 1, text
        else:
            assert len(ids) == len(FILMS), text  # «Ёлок» — не только окончание: не угадываем


def test_case_match_for_two_films_is_not_found():  # L-8b, L-10
    films = [film(1, "Брат"), film(7, "Брату")]
    flow = FakeFlow(("ok", ["f1"]))
    s = sess.Session(films, flow=flow, client=None, model="m")
    assert "не нашёл" in s.handle("смотрела Брате").lower()
    s.handle("драма")
    assert len(flow.calls[0][1]) == 2


def test_case_match_for_remakes_takes_all():  # L-8b: как точное «Дюна»
    films = [film(1, "Дюна"), film(7, "Дюна"), film(8, "Брат")]
    flow = FakeFlow(("ok", ["f8"]))
    s = sess.Session(films, flow=flow, client=None, model="m")
    assert "«Дюна (2001)», «Дюна (2007)»" in s.handle("смотрела Дюну")  # с годом: два разных фильма
    s.handle("драма")
    assert flow.calls[0][1] == ["f8"]


def test_title_before_verb_and_several_titles():  # L-8d
    films = FILMS + [film(7, "Том и Джерри"), film(8, "Аватар")]
    for text, gone in [("Том и Джерри я смотрела", {"f7"}), ("Том и Джерри и аватар я смотрела", {"f7", "f8"}),
                       ("смотрела Брат и Начало", {"f1", "f4"}), ("Левиафан я уже смотрел", {"f6"})]:
        flow = FakeFlow(("ok", ["f2"]))
        s = sess.Session(films, flow=flow, client=None, model="m")
        reply = s.handle(text)
        assert flow.calls == [] and "не нашёл" not in reply.lower(), text
        s.handle("драма")
        assert not gone & set(flow.calls[0][1]) and len(flow.calls[0][1]) == len(films) - len(gone), text


def test_unknown_title_before_verb_is_a_query():  # L-8d
    s, flow = make(("ok", ["f5"]))
    s.handle("хочу фильм, который я ещё не смотрела")
    assert flow.calls[0][0] == "хочу фильм, который я ещё не смотрела"
    assert len(flow.calls[0][1]) == len(FILMS)


def test_not_watched_excludes_nothing():  # L-8e
    for text in ["я не смотрела Брат", "не видел Брат, какой он?", "Брат я не смотрела"]:
        s, flow = make(("ok", ["f5"]))
        s.handle(text)
        assert "f1" in flow.calls[0][1], text
        assert "пуст" in s.handle("/watched").lower(), text


def test_watched_by_number_from_last_answer():  # L-8c
    s, flow = make(("ok", ["f4", "f5"]), ("ok", ["f3"]))
    s.handle("драма")
    assert "Стиляги" in s.handle("смотрела 2")
    assert "нет" in s.handle("смотрела 5").lower()
    s.handle("комедия")
    assert "f5" not in flow.calls[1][1] and "f4" in flow.calls[1][1]  # новый запрос: f4 снова можно
    assert "Стиляги" in s.handle("/watched") and "Начало" not in s.handle("/watched")


def test_unknown_title_is_not_excluded():  # L-10
    s, flow = make(("ok", ["f1"]))
    reply = s.handle("уже смотрел Аватар 7")
    assert "не нашёл" in reply.lower()
    s.handle("драма")
    assert len(flow.calls[0][1]) == len(FILMS)


def test_new_resets_conversation_but_keeps_watched():  # L-11, L-20
    s, flow = make(("ok", ["f1"]), ("ok", ["f1"]))
    s.handle("уже смотрел Ёлки")
    s.handle("драма")
    s.handle("/new")
    assert "запрос" in s.handle("ещё").lower()  # последний запрос сброшен
    s.handle("драма")
    assert "f1" in flow.calls[1][1]   # показанный снова доступен
    assert "f3" not in flow.calls[1][1]  # просмотренный — нет


def test_reply_is_pick_output_without_model_line():  # L-12
    s, _ = make(("ok", ["f4"]))
    reply = s.handle("фантастика")
    assert "Начало" in reply and "Модель" not in reply


def test_all_films_seen_says_so():
    s, flow = make(("ok", ["f1", "f2", "f3"]), ("ok", ["f4", "f5", "f6"]))
    s.handle("драма")
    s.handle("ещё")
    reply = s.handle("ещё")
    assert len(flow.calls) == 2 and "больше" in reply.lower()


def test_error_from_model_becomes_message():  # L-14
    def broken(client, model, query, films):
        raise RuntimeError("connection reset")
    s = sess.Session(FILMS, flow=broken, client=None, model="m")
    assert "ошибка" in s.handle("драма").lower()


class PrintsConditions(FakeFlow):
    """Как pick_big: перед ответом печатает «Условия: …»."""

    def __init__(self, conditions, *answers):
        super().__init__(*answers)
        self.conditions = conditions

    def __call__(self, client, model, query, films):
        print(f"Условия: {self.conditions}")
        return super().__call__(client, model, query, films)


def test_no_match_without_conditions_becomes_question():  # L-6a
    flow = PrintsConditions("нет", ("no_match", []), ("ok", ["f5"]))
    s = sess.Session(FILMS, flow=flow, client=None, model="m")
    reply = s.handle("Парам пам")
    assert "уточните" in reply.lower() and "ничего не нашлось" not in reply.lower()
    s.handle("комедию")
    assert flow.calls[1][0] == "комедию"


def test_no_match_with_conditions_stays_no_match():
    flow = PrintsConditions("до 60 мин", ("no_match", []))
    s = sess.Session(FILMS, flow=flow, client=None, model="m")
    assert "ничего не нашлось" in s.handle("мультфильм до часа").lower()
