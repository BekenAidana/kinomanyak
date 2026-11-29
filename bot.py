"""Legendary: Telegram-бот «Киноманьяк» на локальной qwen3.5:4b (SPEC 15.3).

uv run bot.py   — нужен TELEGRAM_BOT_TOKEN в .env (токен выдаёт @BotFather) и запущенная Ollama.

Long polling через httpx (он уже есть в зависимостях openai): getUpdates → Session.handle → sendMessage.
Подбор — pick_big на films_big.json: модели уходят только 30 кандидатов, проверки кода те же.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable

try:  # openai 3.x ходит через httpx2 — берём тот же клиент, без новой зависимости
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx
from openai import OpenAI

import kino
from profiles import Profiles
from session import Session

API = "https://api.telegram.org/bot{token}/{method}"
TELEGRAM_LIMIT = 4096
COMMANDS = [{"command": "style", "description": "как отвечать: выбрать стиль"},
            {"command": "watched", "description": "что я смотрел"},
            {"command": "favorites", "description": "избранное"},
            {"command": "new", "description": "начать заново"}]
PROFILES_PATH = kino.ROOT / "profiles.json"  # просмотренные и избранное по чатам, в .gitignore (L-19)


def call(http: httpx.Client, token: str, method: str, **params: Any) -> Any:
    response = http.post(API.format(token=token, method=method), json=params, timeout=60)
    response.raise_for_status()
    return response.json().get("result")


def session_factory(profiles_path=PROFILES_PATH) -> Callable[..., Session]:
    """Сессия бота: большой каталог, pick_big, локальная qwen без рассуждений ($0);
    профиль чата — из profiles.json."""
    films = kino.load_films(kino.FILMS_BIG_PATH)
    client = OpenAI(base_url=kino.LOCAL_URL, api_key="ollama", max_retries=0)
    store = Profiles(profiles_path)

    def make(chat: int) -> Session:
        return Session(films, flow=kino.pick_big, client=client, model=kino.LOCAL_MODEL,
                       profile=store.get(chat), save=store.save)

    return make


def poll_once(http: httpx.Client, token: str, sessions: dict, make: Callable,
              offset: int, wait: int = 0) -> int:
    """Один круг long polling. Возвращает новый offset (следующий update_id)."""
    updates = call(http, token, "getUpdates", offset=offset, timeout=wait) or []
    for item in updates:
        offset = max(offset, item["update_id"] + 1)
        if "callback_query" in item:  # нажата кнопка под сообщением (/style)
            press(http, token, sessions, make, item["callback_query"])
            continue
        message = item.get("message") or {}
        text = message.get("text")
        chat = (message.get("chat") or {}).get("id")
        if not text or chat is None:
            continue
        if chat not in sessions:
            sessions[chat] = make(chat)
        try:
            call(http, token, "sendChatAction", chat_id=chat, action="typing")
            reply = sessions[chat].handle(text)
        except Exception as error:  # noqa: BLE001 — бот не падает (L-14)
            reply = f"Произошла ошибка, попробуйте ещё раз ({type(error).__name__})."
        params: dict[str, Any] = {"chat_id": chat, "text": reply[:TELEGRAM_LIMIT]}
        buttons = getattr(sessions[chat], "buttons", None)
        if buttons:  # /style: кнопки под сообщением (L-25)
            params["reply_markup"] = {"inline_keyboard": [[{"text": label, "callback_data": data}]
                                                          for label, data in buttons]}
        call(http, token, "sendMessage", **params)
    return offset


def press(http: httpx.Client, token: str, sessions: dict, make: Callable, query: dict) -> None:
    """Кнопка: убрать «часики» у кнопки (answerCallbackQuery) и ответить подтверждением."""
    call(http, token, "answerCallbackQuery", callback_query_id=query["id"])
    chat = ((query.get("message") or {}).get("chat") or {}).get("id")
    if chat is None:
        return
    if chat not in sessions:
        sessions[chat] = make(chat)
    reply = getattr(sessions[chat], "press", lambda data: None)(query.get("data") or "")
    if reply:
        call(http, token, "sendMessage", chat_id=chat, text=reply)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("Нет TELEGRAM_BOT_TOKEN в .env: создайте бота у @BotFather и впишите токен.")
    make = session_factory()
    sessions: dict[int, Session] = {}
    offset = 0
    print("Бот запущен, Ctrl+C — остановить.")
    with httpx.Client() as http:
        try:
            call(http, token, "setMyCommands", commands=COMMANDS)  # меню «/» в Telegram
        except httpx.HTTPError as error:  # без меню бот всё равно работает
            print("Меню команд не обновлено:", type(error).__name__)
        while True:
            try:
                offset = poll_once(http, token, sessions, make, offset, wait=30)
            except httpx.HTTPError as error:  # сеть пропала — подождать и продолжить
                print("Telegram недоступен:", type(error).__name__)
                time.sleep(5)


if __name__ == "__main__":
    main()
