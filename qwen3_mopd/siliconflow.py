from __future__ import annotations

import json
import os
import random
import socket
import time
import urllib.error
import urllib.request
from .chat_types import ChatCompletion


class SiliconFlowError(RuntimeError):
    pass


class SiliconFlowClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.siliconflow.cn/v1",
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("a SiliconFlow API key is required")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries

    @classmethod
    def from_env(cls, **options) -> SiliconFlowClient:
        api_key = os.environ.get("SILICONFLOW_API_KEY")
        if not api_key:
            raise SiliconFlowError("SILICONFLOW_API_KEY is not set")
        options.setdefault(
            "base_url",
            os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
        )
        return cls(api_key, **options)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = 2048,
        **extra_body,
    ) -> ChatCompletion:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            **extra_body,
        }
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "qwen3-mopd/0.1",
            },
            method="POST",
        )
        response_body = self._send_with_retries(request)
        try:
            data = json.loads(response_body)
            choice = data["choices"][0]
            message = choice["message"]
            content = message["content"]
            if not isinstance(content, str):
                raise TypeError("message.content is not a string")
            return ChatCompletion(
                content=content,
                reasoning_content=message.get("reasoning_content"),
                finish_reason=choice.get("finish_reason"),
                model=data.get("model", model),
                usage=data.get("usage") or {},
            )
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
            raise SiliconFlowError(f"invalid chat completion response: {error}") from error

    def _send_with_retries(self, request: urllib.request.Request) -> str:
        for attempt in range(self._max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as error:
                body = error.read(8192).decode("utf-8", errors="replace")
                retryable = error.code == 429 or 500 <= error.code < 600
                if not retryable or attempt >= self._max_retries:
                    raise SiliconFlowError(
                        f"SiliconFlow HTTP {error.code}: {body}"
                    ) from error
                retry_after = error.headers.get("Retry-After")
                delay = _retry_delay(attempt, retry_after)
            except (urllib.error.URLError, TimeoutError, socket.timeout) as error:
                if attempt >= self._max_retries:
                    raise SiliconFlowError(f"SiliconFlow request failed: {error}") from error
                delay = _retry_delay(attempt, None)
            time.sleep(delay)
        raise AssertionError("unreachable")


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(max(float(retry_after), 0.0), 60.0)
        except ValueError:
            pass
    return min(2**attempt + random.uniform(0.0, 0.25), 30.0)
