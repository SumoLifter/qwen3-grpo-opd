from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ChatCompletion:
    content: str
    reasoning_content: str | None
    finish_reason: str | None
    model: str
    usage: dict[str, Any]


class ChatBackend(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> ChatCompletion: ...


@runtime_checkable
class BatchChatBackend(ChatBackend, Protocol):
    def chat_batch(
        self,
        messages: Sequence[list[dict[str, str]]],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[ChatCompletion]: ...
