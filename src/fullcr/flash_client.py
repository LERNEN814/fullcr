from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any, Protocol

import httpx
from PIL import Image

from fullcr.config import FullCRConfig


class FlashConfigError(ValueError):
    """Raised when Flash API credentials/settings are missing."""


class FlashAPIError(RuntimeError):
    """Raised when Flash API requests fail after retries or return unparseable output."""


class FlashClientProtocol(Protocol):
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[Path] | None = None,
        max_image_side: int = 1024,
    ) -> dict[str, Any]: ...


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def encode_downscaled_image(path: Path, max_side: int = 1024) -> tuple[str, str]:
    """Load an image, downscale its longest edge to max_side, and return (mime_type, base64_data)."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return "image/jpeg", b64


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model output, parsing raw JSON first before fence stripping."""
    text = raw_text.strip()
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        m = _FENCE_RE.search(text)
        candidate = m.group(1).strip() if m else text
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start == -1 or end <= start:
                raise FlashAPIError(f"Model did not return valid JSON object: {raw_text[:300]}") from None
            try:
                parsed = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError as exc:
                raise FlashAPIError(f"Failed to parse JSON payload: {exc}") from exc
    if not isinstance(parsed, dict):
        raise FlashAPIError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


class FlashClient:
    """Unified Gemini-native + OpenAI-compatible Flash multimodal JSON client."""

    def __init__(
        self,
        config: FullCRConfig,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 150.0,
        max_retries: int = 3,
        base_backoff_sec: float = 1.0,
    ) -> None:
        self.config = config
        self.transport = transport
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec

    def _is_gemini_native(self) -> bool:
        url = self.config.flash_base_url.lower()
        return "generativelanguage.googleapis.com" in url and "/openai" not in url

    def _build_request(
        self,
        system_prompt: str,
        user_prompt: str,
        encoded_images: list[tuple[str, str]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = self.config.flash_base_url.rstrip("/")
        if self._is_gemini_native():
            url = f"{base}/models/{self.config.flash_model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.config.flash_api_key,
            }
            parts: list[dict[str, Any]] = [{"text": user_prompt}]
            for mime, b64 in encoded_images:
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }
            return url, headers, payload

        # OpenAI-compatible /chat/completions
        url = f"{base}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.flash_api_key}",
        }
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for mime, b64 in encoded_images:
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        payload = {
            "model": self.config.flash_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        return url, headers, payload

    def _parse_response_text(self, data: dict[str, Any]) -> str:
        if self._is_gemini_native():
            candidates = data.get("candidates") or []
            if not candidates:
                raise FlashAPIError(f"Gemini returned no candidates: {data}")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts)
            if not text.strip():
                raise FlashAPIError(f"Gemini returned empty text parts: {data}")
            return text
        choices = data.get("choices") or []
        if not choices:
            raise FlashAPIError(f"OpenAI-compatible API returned no choices: {data}")
        msg = choices[0].get("message", {}).get("content", "")
        if isinstance(msg, list):
            return "".join(str(x.get("text", "")) for x in msg if isinstance(x, dict))
        return str(msg)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[Path] | None = None,
        max_image_side: int = 1024,
    ) -> dict[str, Any]:
        if not self.config.flash_api_key:
            raise FlashConfigError("FULLCR_FLASH_API_KEY (or GEMINI_API_KEY) is not configured.")

        encoded = [encode_downscaled_image(p, max_side=max_image_side) for p in (images or [])]
        url, headers, payload = self._build_request(system_prompt, user_prompt, encoded)

        last_err: Exception | None = None
        with httpx.Client(transport=self.transport, timeout=self.timeout_sec) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code in {429, 500, 502, 503, 504}:
                        last_err = FlashAPIError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                        if attempt < self.max_retries:
                            if self.base_backoff_sec > 0:
                                time.sleep(self.base_backoff_sec * (2**attempt))
                            continue
                        raise last_err
                    if resp.status_code >= 400:
                        raise FlashAPIError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                    raw_text = self._parse_response_text(resp.json())
                    return extract_json_object(raw_text)
                except httpx.HTTPError as exc:
                    last_err = FlashAPIError(f"Network error: {exc}")
                    if attempt < self.max_retries:
                        if self.base_backoff_sec > 0:
                            time.sleep(self.base_backoff_sec * (2**attempt))
                        continue
                    raise last_err from exc

        raise last_err or FlashAPIError("Unknown Flash API failure")
