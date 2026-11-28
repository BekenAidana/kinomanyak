"""Legendary, SPEC 15.1: статус clarify — один уточняющий вопрос, без фильмов (L-1 – L-4)."""

from __future__ import annotations

import json

from test_big import BIG
from test_pick import FILMS, Fake, picks

import kino


def clarify(*ids, question="Какой жанр вам ближе?"):
    return {"status": "clarify", "reason": question,
            "picks": [{"film_id": i, "why": "?"} for i in ids]}


def test_schema_accepts_clarify():  # L-1
    assert kino.Choice.model_validate(clarify()).status == "clarify"


def test_pick_clarify_returns_no_films_and_prints_question(tmp_path, monkeypatch, capsys):  # L-2
    monkeypatch.setattr(kino, "JOURNAL", tmp_path / "calls.jsonl")
    outcome, ids = kino.pick(Fake("parsed", clarify()), "m", "посоветуй что-нибудь", FILMS)
    assert (outcome, ids) == ("clarify", [])
    assert "Какой жанр вам ближе?" in capsys.readouterr().out
    row = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()][-1]
    assert row["outcome"] == "clarify" and row["step"] == "choice"


def test_clarify_with_films_shows_nothing(tmp_path, monkeypatch, capsys):  # L-4
    monkeypatch.setattr(kino, "JOURNAL", tmp_path / "calls.jsonl")
    outcome, ids = kino.pick(Fake("parsed", clarify("a1")), "m", "фильм", FILMS)
    assert (outcome, ids) == ("clarify", [])
    assert "Альфа" not in capsys.readouterr().out


def test_pick_big_clarify(tmp_path, monkeypatch):  # L-2 для Epic-пути бота
    monkeypatch.setattr(kino, "JOURNAL", tmp_path / "calls.jsonl")
    assert kino.pick_big(Fake("parsed", clarify()), "m", "фильм", BIG) == ("clarify", [])


def test_prompt_allows_clarify_only_for_empty_queries():  # L-3
    assert "clarify" in kino.INSTRUCTIONS
    assert "уточняющий вопрос" in kino.INSTRUCTIONS


def test_ok_still_works_after_clarify_added(tmp_path, monkeypatch):
    monkeypatch.setattr(kino, "JOURNAL", tmp_path / "calls.jsonl")
    assert kino.pick(Fake("parsed", picks("a1")), "m", "драма", FILMS) == ("ok", ["a1"])
