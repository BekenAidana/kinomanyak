"""Legendary, SPEC 15.5: профиль чата — просмотренные и избранное, файл profiles.json (L-19 – L-24)."""

from __future__ import annotations

import json

import bot
import profiles
import session as sess
from test_session import FILMS, FakeFlow


def make(store=None, chat=1, *answers):
    flow = FakeFlow(*answers)
    if store is None:
        return sess.Session(FILMS, flow=flow, client=None, model="m"), flow
    return sess.Session(FILMS, flow=flow, client=None, model="m",
                        profile=store.get(chat), save=store.save), flow


def test_watched_survives_restart(tmp_path):  # L-19, L-20
    path = tmp_path / "profiles.json"
    s, _ = make(profiles.Profiles(path))
    s.handle("уже смотрел Брат")
    assert json.loads(path.read_text(encoding="utf-8"))["1"]["watched"] == ["f1"]
    s2, flow = make(profiles.Profiles(path), 1, ("ok", ["f4"]))  # бот перезапущен
    s2.handle("драма")
    assert "f1" not in flow.calls[0][1]


def test_profiles_are_per_chat(tmp_path):  # L-19, L-15
    store = profiles.Profiles(tmp_path / "profiles.json")
    a, _ = make(store, 1)
    b, flow = make(store, 2, ("ok", ["f4"]))
    a.handle("уже смотрел Брат")
    b.handle("драма")
    assert "f1" in flow.calls[0][1]


def test_add_favorite_by_title_variants():  # L-21
    for text in ["в избранное Начало", "добавь Начало в избранное", "«Начало» в избранное",
                 "таңдаулыға Начало", "add Inception to favorites", "Начало добавь избранное",
                 "в избранные Начало", "Начало добавь в избранное", "добавь в избранное Начала"]:
        s, flow = make()
        reply = s.handle(text)
        assert "Начало" in reply and flow.calls == [], text
        assert "Начало" in s.handle("/favorites"), text


def test_add_favorite_by_number_from_last_answer():  # L-21
    s, _ = make(None, 1, ("ok", ["f4", "f5"]))
    s.handle("драма")
    assert "Стиляги" in s.handle("в избранное 2")
    assert "Стиляги" in s.handle("избранное") and "Начало" not in s.handle("избранное")


def test_favorite_not_found_adds_nothing():  # L-21
    s, _ = make()
    assert "не нашёл" in s.handle("в избранное Аватар 7").lower()
    assert "нет" in s.handle("в избранное 3").lower()  # ответа с фильмами ещё не было
    assert "какой фильм" in s.handle("в избранное").lower()
    assert "пуст" in s.handle("/favorites").lower()


def test_lists_are_printed_by_code_without_model():  # L-22
    s, flow = make()
    assert "пуст" in s.handle("/watched").lower()
    s.handle("уже смотрел Левиафан")
    s.handle("в избранное Ёлки")
    for text in ["/watched", "что я смотрел", "Просмотренные", "/watched@kinomanyak_bot",
                 "список просмотренных", "покажи что я смотрела", "что я уже смотрела?"]:
        reply = s.handle(text)
        assert "Левиафан (2006)" in reply and "Ёлки" not in reply, text
    for text in ["/favorites", "избранное", "моё избранное", "покажи избранное"]:
        reply = s.handle(text)
        assert "Ёлки (2003)" in reply and "Левиафан" not in reply, text
    assert flow.calls == []


def test_remove_from_lists():  # L-23
    s, flow = make(None, 1, ("ok", ["f5"]))
    s.handle("уже смотрел Брат")
    s.handle("в избранное Ёлки")
    assert "Брат" in s.handle("убери Брат из просмотренных")
    assert "Ёлки" in s.handle("удали Ёлки из избранного")
    assert "пуст" in s.handle("/watched").lower() and "пуст" in s.handle("/favorites").lower()
    s.handle("драма")
    assert "f1" in flow.calls[0][1]
    assert "нет" in s.handle("убери Начало из избранного").lower()


def test_broken_file_starts_empty(tmp_path):  # L-24
    path = tmp_path / "profiles.json"
    path.write_text("{не json", encoding="utf-8")
    store = profiles.Profiles(path)
    s, _ = make(store)
    assert "пуст" in s.handle("/watched").lower()
    s.handle("уже смотрел Брат")
    assert json.loads(path.read_text(encoding="utf-8"))["1"]["watched"] == ["f1"]


def test_unknown_ids_are_skipped_when_listing(tmp_path):  # L-24
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"1": {"watched": ["gone", "f6"], "favorites": []}}), encoding="utf-8")
    s, _ = make(profiles.Profiles(path))
    reply = s.handle("/watched")
    assert "Левиафан" in reply and "gone" not in reply


def test_save_is_atomic(tmp_path, monkeypatch):  # L-19
    path = tmp_path / "profiles.json"
    store = profiles.Profiles(path)
    store.get(1)["favorites"].append("f1")
    store.save()
    assert not list(tmp_path.glob("*.tmp"))
    assert json.loads(path.read_text(encoding="utf-8"))["1"]["favorites"] == ["f1"]


def test_bot_sessions_use_profiles_file(tmp_path, monkeypatch):  # L-19
    monkeypatch.setattr(bot.kino, "load_films", lambda path=None: FILMS)
    make_session = bot.session_factory(tmp_path / "profiles.json")
    s = make_session(7)
    s.handle("уже смотрел Брат")
    assert json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))["7"]["watched"] == ["f1"]
