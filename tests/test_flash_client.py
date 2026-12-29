import base64
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from fullcr.config import FullCRConfig
from fullcr.flash_client import FlashAPIError, FlashClient, FlashConfigError


def _save_big_image(path: Path, size: tuple[int, int] = (2400, 3200)) -> Path:
    im = Image.new("RGB", size, color=(240, 240, 240))
    im.save(path, format="JPEG")
    return path


def test_gemini_protocol_sends_downscaled_image_and_parses_fenced_json(tmp_path: Path) -> None:
    img_path = _save_big_image(tmp_path / "big.jpg")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        captured["body"] = body
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '```json\n{"ok": true, "items": [1, 2]}\n```'}]
                        }
                    }
                ]
            },
        )

    cfg = FullCRConfig.from_env(
        flash_api_key="gem-key",
        flash_model="gemini-2.5-flash",
        flash_base_url="https://generativelanguage.googleapis.com/v1beta",
    )
    client = FlashClient(cfg, transport=httpx.MockTransport(handler))
    result = client.generate_json("sys", "user", images=[img_path], max_image_side=1024)

    assert result == {"ok": True, "items": [1, 2]}
    assert "models/gemini-2.5-flash:generateContent" in captured["url"]
    parts = captured["body"]["contents"][0]["parts"]
    inline = next(p["inlineData"] for p in parts if "inlineData" in p)
    decoded = Image.open(io.BytesIO(base64.b64decode(inline["data"])))
    assert max(decoded.size) <= 1024


def test_openai_compatible_protocol_parses_json_response(tmp_path: Path) -> None:
    img_path = _save_big_image(tmp_path / "small.jpg", size=(400, 300))
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '{"route": "L3_cetz", "code": "#cetz.canvas({})"}'}}
                ]
            },
        )

    cfg = FullCRConfig.from_env(
        flash_api_key="sk-test",
        flash_model="gpt-4o-mini",
        flash_base_url="https://proxy.example.com/v1",
    )
    client = FlashClient(cfg, transport=httpx.MockTransport(handler))
    result = client.generate_json("sys", "user", images=[img_path])

    assert captured["url"].endswith("/chat/completions")
    assert captured["auth"] == "Bearer sk-test"
    assert result["route"] == "L3_cetz"


def test_retries_on_429_and_raises_clear_error_when_exhausted() -> None:
    attempts = {"count": 0}

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"status": "recovered"}'}]}}]},
        )

    cfg = FullCRConfig.from_env(flash_api_key="gem-key")
    client = FlashClient(cfg, transport=httpx.MockTransport(flaky_handler), base_backoff_sec=0.0)
    res = client.generate_json("sys", "user")
    assert res == {"status": "recovered"}
    assert attempts["count"] == 3

    def always_503(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable")

    bad_client = FlashClient(cfg, transport=httpx.MockTransport(always_503), base_backoff_sec=0.0, max_retries=2)
    with pytest.raises(FlashAPIError):
        bad_client.generate_json("sys", "user")


def test_missing_api_key_raises_config_error() -> None:
    cfg = FullCRConfig.from_env(flash_api_key="", offline=False)
    client = FlashClient(cfg)
    with pytest.raises(FlashConfigError):
        client.generate_json("sys", "user")


def test_extract_json_parses_raw_json_containing_code_fences_first() -> None:
    """Important #8: valid JSON containing triple backticks inside a string value must parse outer JSON."""
    from fullcr.flash_client import extract_json_object

    raw = json.dumps({"route": "L3_pseudocode", "code": "```python\nprint(1)\n```"})
    parsed = extract_json_object(raw)
    assert parsed["route"] == "L3_pseudocode"
    assert "print(1)" in parsed["code"]


def test_gemini_uses_header_not_url_key_and_routes_openai_compat_endpoint() -> None:
    """Important #8: Gemini API key must be in x-goog-api-key header (not ?key= URL), and /openai uses OpenAI protocol."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "headers": dict(request.headers)})
        if "chat/completions" in str(request.url):
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"mode": "openai"}'}}]})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"mode": "gemini"}'}]}}]})

    # Native Gemini -> header x-goog-api-key, no secret in query string
    cfg_gem = FullCRConfig.from_env(
        flash_api_key="SECRET_KEY_XYZ",
        flash_base_url="https://generativelanguage.googleapis.com/v1beta",
    )
    res1 = FlashClient(cfg_gem, transport=httpx.MockTransport(handler)).generate_json("s", "u")
    assert res1["mode"] == "gemini"
    assert "SECRET_KEY_XYZ" not in seen[0]["url"]
    assert seen[0]["headers"].get("x-goog-api-key") == "SECRET_KEY_XYZ"

    # Official Gemini OpenAI-compatible URL -> OpenAI protocol
    cfg_oai = FullCRConfig.from_env(
        flash_api_key="SECRET_KEY_XYZ",
        flash_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
    )
    res2 = FlashClient(cfg_oai, transport=httpx.MockTransport(handler)).generate_json("s", "u")
    assert res2["mode"] == "openai"
    assert seen[1]["url"].endswith("/chat/completions")

