"""Legendary: профили чатов — просмотренные и избранное (SPEC 15.5).

profiles.json: {"<chat_id>": {"watched": [id, …], "favorites": [id, …], "style": "тёплый"}}. Файл в .gitignore —
это данные пользователей. Запись атомарная: временный файл рядом, затем os.replace.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

LISTS = ("watched", "favorites")


class Profiles:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, dict[str, list[str]]] = {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.data = {str(chat): {name: [str(i) for i in (value or {}).get(name, [])] for name in LISTS}
                             for chat, value in raw.items() if isinstance(value, dict)}
                for chat, value in raw.items():  # стиль ответа (SPEC 15.6) — строка или ничего
                    if isinstance(value, dict) and isinstance(value.get("style"), str):
                        self.data[str(chat)]["style"] = value["style"]
        except (OSError, ValueError):  # нет файла или испорчен — пустые профили (L-24)
            self.data = {}

    def get(self, chat: Any) -> dict[str, list[str]]:
        profile = self.data.setdefault(str(chat), {})
        for name in LISTS:
            profile.setdefault(name, [])
        return profile

    def save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)
