"""Isolated subprocess worker for MinerU 4.x local GPU parsing.

Running MinerU in its own process guarantees 100% GPU VRAM reclamation upon exit
and provides a proper __main__ entry point required by Windows multiprocessing.spawn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2

_TIER_MAP = {
    "vlm-transformers": "standard",
    "standard": "standard",
    "pipeline": "basic",
    "basic": "basic",
    "flash": "flash",
    "advanced": "advanced",
}


def _strip_b64(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: (None if k == "image_base64" else _strip_b64(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_b64(x) for x in obj]
    return obj


def _prepare_upscaled_input(src: Path, out_dir: Path) -> Path:
    """Upscale low-resolution smartphone captures (<1200px wide) 2x bicubic for crisp math OCR."""
    data = src.read_bytes()
    import numpy as np

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return src
    h, w = img.shape[:2]
    if w >= 1200:
        return src
    up = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    up_path = out_dir / f"{src.stem}_2x.png"
    ok, buf = cv2.imencode(".png", up)
    if ok:
        buf.tofile(str(up_path))
        return up_path
    return src


def main() -> None:
    ap = argparse.ArgumentParser(description="FullCR isolated MinerU 4.x worker")
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="JSON list of {input, output_json} pairs for batch parsing")
    ap.add_argument("--backend", default="standard")
    args = ap.parse_args()

    tasks: list[tuple[Path, Path]] = []
    if args.manifest is not None:
        raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        for entry in raw_manifest:
            tasks.append((Path(entry["input"]).resolve(), Path(entry["output_json"]).resolve()))
    elif args.input is not None and args.output_json is not None:
        tasks.append((args.input.resolve(), args.output_json.resolve()))
    else:
        ap.error("Specify either --manifest or both --input and --output-json")

    from mineru.parser.mineru_parser import MinerUParser

    tier = _TIER_MAP.get(args.backend.strip().lower(), "standard")
    parser = MinerUParser(tier=tier, parse_mode="auto")  # type: ignore[arg-type]

    for src_path, out_json in tasks:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        parse_src = _prepare_upscaled_input(src_path, out_json.parent)
        result = parser.parse(parse_src)
        payload = _strip_b64(result.middle_json.model_dump(mode="json"))
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
