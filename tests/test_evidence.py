"""А: числа и направления разбирает код; Б: жанр остаётся, только если он есть в запросе."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kino

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("query, expected", [
    ("до двух часов", {"max_minutes": 120}),
    ("фильм длиннее трёх часов", {"min_minutes": 180}),
    ("что-нибудь до полутора часов", {"max_minutes": 90}),
    ("драма длиннее двух с половиной часов", {"min_minutes": 150}),
    ("under 90 minutes", {"max_minutes": 90}),
    ("не дольше 100 минут", {"max_minutes": 100}),
    ("не меньше 2 часов", {"min_minutes": 120}),
    ("бір жарым сағаттан қысқа мультфильм", {"max_minutes": 90}),
    ("екі сағаттан ұзақ тарихи фильм", {"min_minutes": 120}),
    ("фильм на 2 часа", {}),                       # длительность названа, направления нет
])
def test_minutes_with_direction(query, expected):
    found = kino.numbers_in_query(query)
    assert {k: v for k, v in found.items() if k.endswith("minutes")} == expected


@pytest.mark.parametrize("query, expected", [
    ("новое кино после 2020 года", {"year_from": 2021}),
    ("детектив, снятый до 2020го", {"year_to": 2019}),
    ("фильм старше 1970 года", {"year_to": 1969}),
    ("комедия не старше 2015 года", {"year_from": 2015}),
    ("фильм с 2010 года", {"year_from": 2010}),
    ("мультфильм, который выйдет в 2031 году", {"year_from": 2031, "year_to": 2031}),
    ("американский фильм 90-х", {"year_from": 1990, "year_to": 1999}),
    ("фильм на англиском 90х", {"year_from": 1990, "year_to": 1999}),
    ("movies from the 80s", {"year_from": 1980, "year_to": 1989}),
    ("films before 2000", {"year_to": 1999}),
    ("2010 жылдан кейінгі фильм", {"year_from": 2011}),
])
def test_years_with_direction(query, expected):
    found = kino.numbers_in_query(query)
    assert {k: v for k, v in found.items() if k.startswith("year")} == expected


@pytest.mark.parametrize("query, expected", [
    ("рейтинг Rotten Tomatoes от 95%", {"min_rating": 95}),
    ("рейтинг ниже 50%", {"max_rating": 50}),
    ("rating above 80%", {"min_rating": 80}),
])
def test_rating_with_direction(query, expected):
    found = kino.numbers_in_query(query)
    assert {k: v for k, v in found.items() if k.endswith("rating")} == expected


def films():
    return kino.load_films(ROOT / "films_big.json")


def test_code_numbers_override_model_direction():
    # qwen: «после 2020» → year_to 2020 (наоборот); код знает направление
    model = kino.Filters(year_to=2020, max_minutes=120)
    fixed = kino.normalize_filters(model, films(), "новое кино после 2020 года, до двух часов")
    assert (fixed.year_from, fixed.year_to, fixed.max_minutes) == (2021, None, 120)


def test_model_numbers_stay_when_code_sees_no_number():
    # контракт автопроверки (R03): условие, которое разобрала модель, код применяет,
    # даже если в запросе код сам числа не видит («что-нибудь недолгое» → модель 90)
    model = kino.Filters(max_minutes=122, year_to=1965)
    fixed = kino.normalize_filters(model, films(), "доброе кино про Алматы, только не мелодрама")
    assert (fixed.max_minutes, fixed.year_to) == (122, 1965)


def test_rating_words_keep_model_rating():
    model = kino.Filters(min_rating=80)
    fixed = kino.normalize_filters(model, films(), "казахстанское кино, которое хвалят критики")
    assert fixed.min_rating == 80


@pytest.mark.parametrize("query, genre", [
    ("страшный фильм ужастик", "ужасы"),
    ("мульт без ужастиков", "мультфильм"),
    ("советская комедя", "комедия"),
    ("что-нибудь смешное", "комедия"),
    ("тарихи фильм", "исторический"),
    ("қорқынышты фильм", "ужасы"),
    ("фильм для всей семьи", "семейный"),
    ("funny animated movie for kids", "семейный"),
    ("a war movie", "военный"),
    ("про любовь", "мелодрама"),
    ("kazaksha drama", "драма"),
])
def test_genre_named_in_query(query, genre):
    assert kino.genre_named(genre, query)


@pytest.mark.parametrize("query, genre", [
    ("something like Inception", "фантастика"),
    ("что-нибудь старое и спокойное, кроме вестернов", "боевик"),
    ("детектив с юмором", "комедия"),
    ("документалка", "драма"),
])
def test_genre_not_named_in_query(query, genre):
    assert not kino.genre_named(genre, query)


def test_invented_genres_are_dropped_named_kept():
    model = kino.Filters(must_genres=["фантастика"], exclude_genres=["боевик"])
    fixed = kino.normalize_filters(model, films(), "something like Inception")
    assert (fixed.must_genres, fixed.exclude_genres) == (None, None)
    model = kino.Filters(must_genres=["ужасы"], exclude_genres=["мультфильм"])
    fixed = kino.normalize_filters(model, films(), "страшный фильм ужастик, тока не мультик")
    assert (fixed.must_genres, fixed.exclude_genres) == (["ужасы"], ["мультфильм"])


def test_gold_conditions_survive_both_checks():
    # эталон набора не должен потерять ни одного условия
    big = films()
    for path in ["queries.json", "queries_big.json"]:
        for item in json.loads((ROOT / path).read_text(encoding="utf-8")):
            truth = item.get("conditions")
            if truth is None:
                continue
            fixed = kino.normalize_filters(kino.Filters(**truth), big, item["query"])
            # язык проверяет цитата (её в эталоне нет) — здесь только числа и жанры
            got = fixed.model_dump(exclude_none=True)
            got.pop("languages", None)
            assert got == {k: v for k, v in truth.items() if k != "languages"}, item["query"]


def test_code_does_not_add_a_group_the_model_did_not_set():
    # автопроверка S09 / S18: модель условий не вернула — код их не добавляет, в промпт идёт весь каталог;
    # правило А исправляет числа модели, а не ставит условия за неё
    fixed = kino.normalize_filters(kino.Filters(), films(),
                                   "что посмотреть с мамой на казахском, до двух часов")
    assert (fixed.max_minutes, fixed.min_minutes, fixed.year_from, fixed.year_to) == (None,) * 4


def test_code_fixes_only_groups_the_model_set():
    model = kino.Filters(year_to=2020)  # годы модель поставила (наоборот), минуты — нет
    fixed = kino.normalize_filters(model, films(), "новое кино после 2020 года, до двух часов")
    assert (fixed.year_from, fixed.year_to, fixed.max_minutes) == (2021, None, None)
