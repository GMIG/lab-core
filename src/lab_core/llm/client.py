from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import threading
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.request import Request, urlopen
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import SecretStr

from lab_core.models import LLMSettings


class ProviderSettingsLike(Protocol):
    openrouter_api_key: str | None
    openrouter_base_url: str
    ollama_base_url: str


def _effective_provider(llm_settings: LLMSettings) -> str:
    return llm_settings.provider or "openrouter"


@dataclass(frozen=True)
class _OpenRouterConnectionKey:
    provider: str
    base_url: str
    api_key_fingerprint: str


@dataclass
class _LoopScopedAsyncClient:
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]
    client: Any


@dataclass
class _OpenRouterConnectionResources:
    http_client: Any
    http_async_clients: dict[int, _LoopScopedAsyncClient] = field(default_factory=dict)


_OPENROUTER_CONNECTIONS_LOCK = threading.Lock()
_OPENROUTER_CONNECTIONS: dict[
    _OpenRouterConnectionKey,
    _OpenRouterConnectionResources,
] = {}


class _DirectOllamaChatModel:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        temperature: float | None = None,
        num_predict: int | None = None,
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.num_predict = num_predict
        self.client_kwargs = client_kwargs or {}

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Any = None,
    ) -> AIMessage:
        callbacks, metadata = _callback_config(config)
        run_id = uuid4()
        await _notify_chat_model_start(callbacks, messages, metadata, run_id)
        try:
            content = await asyncio.to_thread(self._invoke_sync, messages)
        except BaseException as exc:
            await _notify_llm_error(callbacks, exc, run_id)
            raise
        message = AIMessage(content=content)
        await _notify_llm_end(
            callbacks,
            LLMResult(generations=[[ChatGeneration(message=message)]]),
            run_id,
        )
        return message

    def _invoke_sync(self, messages: list[BaseMessage]) -> str:
        timeout = self.client_kwargs.get("timeout")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_ollama_message(message) for message in messages],
            "stream": False,
        }
        options: dict[str, Any] = {}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict
        if options:
            payload["options"] = options

        request = Request(
            f"{self.base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=timeout) as response:
            response_payload = json.loads(response.read().decode("utf-8"))

        if not isinstance(response_payload, dict):
            raise RuntimeError("Ollama response must be a JSON object")

        message = response_payload.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]

        raise RuntimeError("Ollama response did not contain message content")


def _ollama_message(message: BaseMessage) -> dict[str, str]:
    role_by_type = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }
    role = role_by_type.get(message.type, message.type)
    content = message.content
    if isinstance(content, str):
        text = content
    else:
        text = str(content)
    return {"role": role, "content": text}


def _callback_config(config: Any) -> tuple[list[Any], dict[str, Any]]:
    if not isinstance(config, Mapping):
        return [], {}

    raw_callbacks = config.get("callbacks")
    if raw_callbacks is None:
        callbacks: list[Any] = []
    elif isinstance(raw_callbacks, list):
        callbacks = raw_callbacks
    else:
        callbacks = [raw_callbacks]

    raw_metadata = config.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    return callbacks, metadata


async def _call_callback_method(method: Any, **kwargs: Any) -> None:
    try:
        result = method(**kwargs)
        if inspect.isawaitable(result):
            await result
    except Exception:
        return


async def _notify_chat_model_start(
    callbacks: list[Any],
    messages: list[BaseMessage],
    metadata: dict[str, Any],
    run_id: Any,
) -> None:
    for callback in callbacks:
        method = getattr(callback, "on_chat_model_start", None)
        if method is None:
            continue
        await _call_callback_method(
            method,
            serialized={"name": "_DirectOllamaChatModel"},
            messages=[messages],
            run_id=run_id,
            metadata=metadata,
        )


async def _notify_llm_end(
    callbacks: list[Any],
    response: LLMResult,
    run_id: Any,
) -> None:
    for callback in callbacks:
        method = getattr(callback, "on_llm_end", None)
        if method is None:
            continue
        await _call_callback_method(method, response=response, run_id=run_id)


async def _notify_llm_error(
    callbacks: list[Any],
    error: BaseException,
    run_id: Any,
) -> None:
    for callback in callbacks:
        method = getattr(callback, "on_llm_error", None)
        if method is None:
            continue
        await _call_callback_method(method, error=error, run_id=run_id)


def _api_key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _openrouter_connection_key(
    settings: ProviderSettingsLike,
) -> _OpenRouterConnectionKey:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    return _OpenRouterConnectionKey(
        provider="openrouter",
        base_url=settings.openrouter_base_url,
        api_key_fingerprint=_api_key_fingerprint(settings.openrouter_api_key),
    )


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _build_sync_http_client() -> Any:
    import httpx

    return httpx.Client()


def _build_async_http_client() -> Any:
    import httpx

    return httpx.AsyncClient()


def _cached_openrouter_http_clients(
    settings: ProviderSettingsLike,
) -> dict[str, Any]:
    key = _openrouter_connection_key(settings)
    loop = _running_loop()
    with _OPENROUTER_CONNECTIONS_LOCK:
        resources = _OPENROUTER_CONNECTIONS.get(key)
        if resources is None:
            resources = _OpenRouterConnectionResources(
                http_client=_build_sync_http_client()
            )
            _OPENROUTER_CONNECTIONS[key] = resources

        clients: dict[str, Any] = {"http_client": resources.http_client}
        if loop is None:
            return clients

        loop_id = id(loop)
        scoped_client = resources.http_async_clients.get(loop_id)
        if scoped_client is None or scoped_client.loop_ref() is not loop:
            scoped_client = _LoopScopedAsyncClient(
                loop_ref=weakref.ref(loop),
                client=_build_async_http_client(),
            )
            resources.http_async_clients[loop_id] = scoped_client
        clients["http_async_client"] = scoped_client.client
        return clients


async def close_cached_async_clients_for_current_loop() -> None:
    loop = asyncio.get_running_loop()
    clients: list[Any] = []
    with _OPENROUTER_CONNECTIONS_LOCK:
        for resources in _OPENROUTER_CONNECTIONS.values():
            loop_ids = [
                loop_id
                for loop_id, scoped_client in resources.http_async_clients.items()
                if scoped_client.loop_ref() is loop
            ]
            for loop_id in loop_ids:
                clients.append(resources.http_async_clients.pop(loop_id).client)

    for client in clients:
        close = getattr(client, "aclose", None)
        if close is None:
            continue
        result = close()
        if inspect.isawaitable(result):
            await result


def build_chat_openai_kwargs(
    *,
    settings: ProviderSettingsLike,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not settings.openrouter_api_key:
        raise RuntimeError("OpenRouter API key unavailable")
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")

    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "api_key": SecretStr(settings.openrouter_api_key),
        "base_url": settings.openrouter_base_url,
        "temperature": llm_settings.temperature,
        "max_completion_tokens": llm_settings.max_tokens,
    }
    if llm_settings.reasoning is not None:
        kwargs["reasoning"] = llm_settings.reasoning
    return kwargs


def build_chat_ollama_kwargs(
    *,
    settings: ProviderSettingsLike,
    llm_settings: LLMSettings,
) -> dict[str, Any]:
    if not llm_settings.model:
        raise RuntimeError("LLM model unavailable")

    kwargs: dict[str, Any] = {
        "model": llm_settings.model,
        "base_url": settings.ollama_base_url,
    }
    if llm_settings.temperature is not None:
        kwargs["temperature"] = llm_settings.temperature
    if llm_settings.max_tokens is not None:
        kwargs["num_predict"] = llm_settings.max_tokens
    if llm_settings.timeout_seconds is not None:
        kwargs["client_kwargs"] = {"timeout": llm_settings.timeout_seconds}
    return kwargs


def build_chat_model(
    *,
    settings: ProviderSettingsLike,
    llm_settings: LLMSettings,
) -> Any:
    provider = _effective_provider(llm_settings)
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        kwargs = build_chat_openai_kwargs(
            settings=settings,
            llm_settings=llm_settings,
        )
        kwargs.update(_cached_openrouter_http_clients(settings))
        return ChatOpenAI(**kwargs)

    if provider == "ollama":
        return _DirectOllamaChatModel(
            **build_chat_ollama_kwargs(
                settings=settings,
                llm_settings=llm_settings,
            )
        )

    raise RuntimeError(f"unsupported LLM provider: {provider}")
