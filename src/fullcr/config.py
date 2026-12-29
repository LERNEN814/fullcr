from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _load_local_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE lines from local .env without overriding existing process env vars."""
    target = env_path or (Path.cwd() / ".env")
    if not target.is_file():
        return
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return


def default_model_cache_dir() -> Path:
    """Resolve cross-platform default model cache directory without hardcoding machine paths."""
    if env_dir := os.getenv("FULLCR_MODEL_CACHE_DIR"):
        return Path(env_dir)
    if hf_home := os.getenv("HF_HOME"):
        return Path(hf_home)
    return Path.cwd() / ".fullcr_models"


@dataclass
class FullCRConfig:
    """Runtime configuration for the FullCR pipeline."""

    flash_api_key: str = ""
    flash_model: str = "gemini-2.5-flash"
    flash_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    offline: bool = False
    device: str = "cuda"
    model_cache_dir: Path = field(default_factory=default_model_cache_dir)
    uvdoc_model_id: str = "PaddlePaddle/UVDoc_safetensors"
    mineru_backend: str = "vlm-transformers"
    typst_bin: str = "typst"
    max_l3_retries: int = 2
    max_boxfit_retries: int = 2
    vram_budget_gb: float = 6.5
    qa_image_max_side: int = 1536
    pdf_dpi: int = 300

    @classmethod
    def from_env(cls, **overrides: Any) -> "FullCRConfig":
        _load_local_dotenv()
        api_key = os.getenv("FULLCR_FLASH_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
        model = os.getenv("FULLCR_FLASH_MODEL", "gemini-2.5-flash")
        base_url = os.getenv(
            "FULLCR_FLASH_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        )
        cache_dir = default_model_cache_dir()
        offline_env = os.getenv("FULLCR_OFFLINE", "").lower() in {"1", "true", "yes"}
        device = os.getenv("FULLCR_DEVICE", "cuda")
        mineru_backend = os.getenv("FULLCR_MINERU_BACKEND", "vlm-transformers")
        typst_bin = os.getenv("FULLCR_TYPST_BIN", "typst")

        data: dict[str, Any] = {
            "flash_api_key": api_key,
            "flash_model": model,
            "flash_base_url": base_url,
            "offline": offline_env,
            "device": device,
            "model_cache_dir": cache_dir,
            "mineru_backend": mineru_backend,
            "typst_bin": typst_bin,
        }
        data.update(overrides)
        if not isinstance(data["model_cache_dir"], Path):
            data["model_cache_dir"] = Path(data["model_cache_dir"])
        return cls(**data)
