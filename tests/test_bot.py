"""Legendary, SPEC 15.3: Telegram long polling без сети — поддельный Telegram (L-13 – L-15)."""

from __future__ import annotations

import json

try:  # openai 3.x ходит через httpx2 — берём тот же клиент, без новой зависимости
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

import bot


def fake_telegram(updates):
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        if method == "getUpdates":
            return httpx.Response(200, json={"ok": True, "result": updates})
        body = json.loads(request.content or b"{}")
        if method == "sendMessage":
            sent.append(body)
        return httpx.Response(200, json={"ok": True, "result": {}})

    return httpx.Client(transport=httpx.MockTransport(handler)), sent


def update(uid, chat, text):
    return {"update_id": uid, "message": {"chat": {"id": chat}, "text": text}}


class Echo:
    def __init__(self, chat):
        self.chat = chat
        self.seen = []

    def handle(self, text):
        self.seen.append(text)
        return f"{self.chat}: {text}"


def test_each_chat_has_its_own_session_and_offset_moves():  # L-13, L-15
    http, sent = fake_telegram([update(5, 1, "драма"), update(6, 2, "комедия"),
                                update(7, 1, "ещё")])
    sessions = {}
    offset = bot.poll_once(http, "TOKEN", sessions, Echo, offset=0)
    assert offset == 8
    assert [m["chat_id"] for m in sent] == [1, 2, 1]
    assert sessions[1].seen == ["драма", "ещё"] and sessions[2].seen == ["комедия"]
    assert sent[2]["text"] == "1: ещё"


def test_session_error_becomes_message_and_bot_continues():  # L-14
    class Broken:
        def __init__(self, chat):
            pass

        def handle(self, text):
            raise RuntimeError("boom")

    http, sent = fake_telegram([update(1, 9, "драма")])
    assert bot.poll_once(http, "T", {}, Broken, offset=0) == 2
    assert "ошибка" in sent[0]["text"].lower()


def test_long_reply_is_cut_to_telegram_limit():
    http, sent = fake_telegram([update(1, 3, "x")])

    class Long:
        def __init__(self, chat):
            pass

        def handle(self, text):
            return "а" * 5000

    bot.poll_once(http, "T", {}, Long, offset=0)
    assert len(sent[0]["text"]) <= 4096


def test_messages_without_text_are_skipped():
    http, sent = fake_telegram([{"update_id": 3, "message": {"chat": {"id": 1}}}])
    assert bot.poll_once(http, "T", {}, Echo, offset=0) == 4 and sent == []


def test_bot_uses_big_catalog_and_local_qwen():  # L-5
    made = bot.session_factory()(chat=1)
    assert len(made.films) > 1000
    assert made.model == "qwen3.5:4b" and made.flow.__name__ == "pick_big"
