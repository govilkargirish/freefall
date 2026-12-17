"""Anthropic Messages API (streaming SSE) over httpx."""

from __future__ import annotations

from typing import AsyncIterator, Sequence

from ._http import sse_json
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

API_VERSION = "2023-06-01"


EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
# Models that reject output_config.effort: never sent to them.
NO_EFFORT = (
    "claude-3",
    "claude-haiku-4",
    "claude-sonnet-4-5",
    "claude-sonnet-4-2",
    "claude-sonnet-4-0",
    "claude-opus-4-0",
    "claude-opus-4-1",
    "claude-opus-4-2",
)


def supports_effort(model: str) -> bool:
    name = model.strip().lower().replace(".", "-")
    return not name.startswith(NO_EFFORT)


def build_payload(
    model: str, messages: list[Message], images: Sequence[Frame], max_tokens: int, effort: str = ""
) -> dict:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    convo: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        convo.append({"role": m.role, "content": [{"type": "text", "text": m.content}]})
    if images:
        if not convo or convo[-1]["role"] != "user":
            convo.append({"role": "user", "content": []})
        blocks = [
            {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
        ]
        # Images before the text of the last user turn, as Anthropic recommends.
        convo[-1]["content"] = blocks + convo[-1]["content"]
    payload = {"model": model, "max_tokens": max_tokens, "messages": convo, "stream": True}
    if system:
        payload["system"] = system
    if effort:
        # Config anthropic_effort: how much the model thinks before answering
        # (thinking counts against max_tokens). Sent only when set.
        payload["output_config"] = {"effort": effort}
    return payload


class AnthropicProvider:
    supports_images = True
    supports_audio_in = False

    def __init__(self, model: str, api_key: str | None, base_url: str, effort: str = ""):
        self.model = model
        effort = (effort or "").strip().lower()
        self.effort = effort if effort in EFFORTS and supports_effort(model) else ""
        self.name = f"anthropic:{model}"
        self._key = api_key
        self.base_url = base_url
        self.timing = StreamTiming()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        if not self._key:
            raise ProviderError("no Anthropic API key (set ANTHROPIC_API_KEY)")
        self.timing = StreamTiming()
        headers = {"x-api-key": self._key, "anthropic-version": API_VERSION, "content-type": "application/json"}
        payload = build_payload(self.model, messages, images, max_tokens, self.effort)
        async for ev in sse_json(
            f"{self.base_url}/messages", headers=headers, payload=payload, timing=self.timing, base_url=self.base_url
        ):
            kind = ev.get("type")
            if kind == "content_block_delta":
                delta = ev.get("delta")
                if not isinstance(delta, dict):
                    raise ProviderError("Anthropic sent an invalid content block delta")
                if delta.get("type") != "text_delta":
                    continue
                text = delta.get("text")
                if not isinstance(text, str):
                    raise ProviderError("Anthropic sent an invalid content block delta")
                if text:
                    self.timing.mark_token()
                    yield text
            elif kind == "message_start":
                usage = ev.get("message", {}).get("usage", {})
                self.timing.input_tokens = usage.get("input_tokens")
            elif kind == "message_delta":
                self.timing.output_tokens = ev.get("usage", {}).get("output_tokens")
            elif kind == "error":
                raise ProviderError(f"Anthropic error: {ev.get('error', {}).get('type', 'unknown')}")
            elif kind == "message_stop":
                self.timing.mark_done()
                return
        raise ProviderError("Anthropic stream ended before message_stop")


def create(model: str, config) -> AnthropicProvider:
    return AnthropicProvider(
        model,
        config.api_key("anthropic"),
        config.base_url("anthropic"),
        effort=getattr(config, "anthropic_effort", ""),
    )
