"""Legendary, SPEC 15.6: стиль ответа — только фразы кода, выбор фильмов не меняется (L-25 – L-28)."""

from __future__ import annotations

import json

try:
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

import bot
import profiles
import session as sess
import styles
from test_session import FILMS, FakeFlow
from test_profiles import make

LABELS = ["дерзкий: Тарантино", "по пунктам: Андерсон", "тёплый: Миядзаки", "странный: Линч",
          "местный: Жырау", "ироничный: Сноб", "обычный"]


def choose(s, key):
    return s.press(styles.CALLBACK + key)


def test_greeting_mentions_style():  # L-25
    s, _ = make()
    assert "/style" in s.handle("/start")


def test_style_command_gives_buttons():  # L-25
    s, flow = make()
    s.handle("/style")
    assert [label for label, _ in s.buttons] == LABELS and flow.calls == []
    s.handle("/style@kinomanyak_bot")
    assert s.buttons
    s.handle("/watched")
    assert s.buttons is None  # кнопки только к ответу на /style


def test_press_button_chooses_style():  # L-25
    s, _ = make()
    s.handle("/style")
    label, data = s.buttons[2]
    reply = s.press(data)
    assert s.profile["style"] == "тёплый" and "Миядзаки" in reply and label == "тёплый: Миядзаки"
    assert s.press("style:нолан") is None and s.profile["style"] == "тёплый"


def test_style_word_without_command_is_a_query():  # L-25
    s, flow = make(None, 1, ("ok", ["f1"]))
    s.handle("тёплый")
    assert "style" not in s.profile and flow.calls[0][0] == "тёплый"


def test_style_survives_new_and_restart(tmp_path):  # L-25
    path = tmp_path / "profiles.json"
    s, _ = make(profiles.Profiles(path))
    choose(s, "ироничный")
    s.handle("/new")
    assert s.profile["style"] == "ироничный"
    assert json.loads(path.read_text(encoding="utf-8"))["1"]["style"] == "ироничный"
    s2, _ = make(profiles.Profiles(path))
    assert s2.profile["style"] == "ироничный"


def styled_lines(event):
    return {line for key, style in styles.STYLES.items() for line in style[event]}


def test_style_does_not_change_what_model_sees_or_cards():  # L-26
    replies, calls = {}, {}
    for style in styles.STYLES:
        s, flow = make(None, 1, ("ok", ["f4", "f5"]))
        choose(s, style)
        replies[style] = s.handle("драма")
        calls[style] = flow.calls
    assert all(c == calls["обычный"] for c in calls.values())
    assert replies["обычный"] == "Начало\nСтиляги"
    for style, reply in replies.items():
        assert reply.startswith("Начало\nСтиляги"), style  # карточки — вывод pick_big без правок
        if style != "обычный":
            assert reply.split("\n\n")[-1] in styles.STYLES[style]["recommendation"], style  # реплика в конце


def test_useful_text_is_kept_and_line_is_added_at_end():  # L-26
    s, _ = make()
    choose(s, "дерзкий")
    reply = s.handle("уже смотрел Брат")
    text, line = reply.split("\n\n")
    assert text == "Понял, больше не покажу: «Брат (2001)»." and line in styles.STYLES["дерзкий"]["watched"]
    text, line = s.handle("в избранное Брат").split("\n\n")
    assert text == "Добавил в избранное: «Брат (2001)»." and line in styles.STYLES["дерзкий"]["favorite"]


def test_clarify_keeps_question_and_adds_line():  # L-26, L-6a
    from test_session import PrintsConditions
    flow = PrintsConditions("нет", ("no_match", []))
    s = sess.Session(FILMS, flow=flow, client=None, model="m")
    choose(s, "по пунктам")
    question, line = s.handle("Парам пам").split("\n\n")
    assert question == sess.CLARIFY_QUESTION and line in styles.STYLES["по пунктам"]["clarify"]


def test_more_none_and_all_seen_lines():  # L-26
    s, _ = make(None, 1, ("ok", ["f1", "f2", "f3"]), ("ok", ["f4", "f5", "f6"]))
    choose(s, "странный")
    s.handle("драма")
    s.handle("ещё")
    reply = s.handle("ещё")
    assert reply.startswith("Больше фильмов нет") and reply.split("\n\n")[-1] in styles.STYLES["странный"]["all_seen"]
    s2, _ = make(None, 1, ("ok", ["f1"]), ("no_match", []))
    choose(s2, "тёплый")
    s2.handle("драма")
    reply = s2.handle("ещё")
    assert reply.startswith("Больше подходящих фильмов нет") and \
        reply.split("\n\n")[-1] in styles.STYLES["тёплый"]["more_none"]


def test_line_is_not_repeated_twice_in_a_row():  # L-26
    s, _ = make()
    choose(s, "ироничный")
    previous = None
    for _ in range(30):
        line = s.handle("в избранное Брат").split("\n\n")[-1]
        assert line != previous
        previous = line
    s.handle("/watched")  # служебный ответ — без реплики
    assert "\n\n" not in s.handle("/favorites").split("1.")[0]


def test_one_line_per_message_and_none_on_errors():  # L-26
    s, _ = make(None, 1, ("ok", ["f4"]))
    choose(s, "местный")
    reply = s.handle("уже смотрел Брат, посоветуй драму")
    assert sum(reply.count(x) for x in styled_lines("watched") | styled_lines("recommendation")) == 1

    def broken(client, model, query, films):
        raise RuntimeError("connection reset")
    s2 = sess.Session(FILMS, flow=broken, client=None, model="m")
    choose(s2, "местный")
    assert "\n\n" not in s2.handle("драма")
    assert "\n\n" not in s2.handle("в избранное Аватар 7")  # «не нашёл» — тоже служебное


def test_180_lines_all_unique_and_no_first_person_claims():  # L-26, L-27
    all_lines = []
    for name, style in styles.STYLES.items():
        for event in styles.EVENTS:
            assert len(style[event]) == (0 if name == styles.NORMAL else 5), (name, event)
            all_lines += style[event]
    assert len(all_lines) == 180 and len(set(all_lines)) == 180
    for text in all_lines:
        assert not any(f"я {who}" in text for who in ("Тарантино", "Андерсон", "Миядзаки", "Линч"))


def test_unknown_style_in_profile_falls_back_to_normal():  # L-28
    s = sess.Session(FILMS, flow=FakeFlow(("ok", ["f1"])), client=None, model="m",
                     profile={"watched": [], "favorites": [], "style": "нолан"})
    assert s.handle("уже смотрел Брат") == "Понял, больше не покажу: «Брат (2001)»."


def test_bot_sends_inline_buttons_and_handles_press():  # L-25
    sent, answered = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content or b"{}")
        if method == "getUpdates":
            return httpx.Response(200, json={"ok": True, "result": [
                {"update_id": 1, "message": {"chat": {"id": 5}, "text": "/style"}},
                {"update_id": 2, "callback_query": {"id": "q1", "data": "style:странный",
                                                    "message": {"chat": {"id": 5}}}}]})
        if method == "sendMessage":
            sent.append(body)
        if method == "answerCallbackQuery":
            answered.append(body["callback_query_id"])
        return httpx.Response(200, json={"ok": True, "result": {}})

    sessions = {}
    http = httpx.Client(transport=httpx.MockTransport(handler))
    offset = bot.poll_once(http, "TOKEN", sessions,
                           lambda chat: sess.Session(FILMS, flow=FakeFlow(), client=None, model="m"), offset=0)
    assert offset == 3
    keyboard = sent[0]["reply_markup"]["inline_keyboard"]
    assert [row[0]["text"] for row in keyboard] == LABELS
    assert keyboard[3][0]["callback_data"] == "style:странный"
    assert answered == ["q1"] and "Линч" in sent[1]["text"] and "reply_markup" not in sent[1]
    assert sessions[5].profile["style"] == "странный"
