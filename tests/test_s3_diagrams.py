from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fullcr.config import FullCRConfig
from fullcr.schema import Block, FigureLabel, PageIR, PageMeta
from fullcr.stages.s3_diagrams import (
    classify_figure_heuristic,
    compile_l3_preview,
    process_l2_figure,
    run_stage3,
)


def _make_circuit_crop() -> np.ndarray:
    img = np.full((220, 320, 3), 240, dtype=np.uint8)
    cv2.line(img, (40, 60), (240, 60), (20, 20, 20), 2)
    cv2.line(img, (40, 150), (240, 150), (20, 20, 20), 2)
    cv2.rectangle(img, (225, 75), (255, 135), (20, 20, 20), 2)
    cv2.circle(img, (240, 60), 4, (20, 20, 20), 2)
    cv2.circle(img, (240, 150), 4, (20, 20, 20), 2)
    return img


def _make_color_photo_crop() -> np.ndarray:
    rng = np.random.default_rng(42)
    h, w = 220, 320
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    b = np.broadcast_to(x, (h, w)).copy()
    g = np.broadcast_to(y, (h, w)).copy()
    r = ((b.astype(np.int32) + g.astype(np.int32)) // 2).astype(np.uint8)
    photo = np.stack([b, g, r], axis=-1)
    noise = rng.integers(0, 35, size=photo.shape, dtype=np.uint8)
    return cv2.add(photo, noise)


def _make_page_with_figure(tmp_path: Path, caption: str = "图 17-9 终端接负载阻抗 Z_2 的传输线") -> tuple[PageIR, Path, Path]:
    page_clean = np.full((600, 500, 3), 255, dtype=np.uint8)
    page_orig = np.full((600, 500, 3), 235, dtype=np.uint8)
    crop = _make_circuit_crop()
    page_clean[200:420, 150:470] = crop
    page_orig[200:420, 150:470] = crop
    # Red student pen arrow only in orig
    cv2.arrowedLine(page_orig, (180, 220), (220, 260), (20, 20, 220), 2)

    clean_path = tmp_path / "clean_page.png"
    orig_path = tmp_path / "dewarped_orig.png"
    cv2.imwrite(str(clean_path), page_clean)
    cv2.imwrite(str(orig_path), page_orig)

    ir = PageIR(
        page_idx=0,
        page_meta=PageMeta(width_px=500, height_px=600, aspect_ratio=500 / 600),
        blocks=[
            Block(
                id="b_fig",
                type="figure",
                bbox_norm=(0.30, 200 / 600, 470 / 500, 420 / 600),
                reading_order=0,
                caption_block_id="b_cap",
                in_figure_spans=[FigureLabel(text="Z_2", bbox_rel=(0.65, 0.35, 0.85, 0.55))],
            ),
            Block(
                id="b_cap",
                type="figure_caption",
                bbox_norm=(0.30, 430 / 600, 470 / 500, 470 / 600),
                reading_order=1,
                content=caption,
            ),
            Block(
                id="b_code",
                type="pseudocode",
                bbox_norm=(0.10, 0.80, 0.90, 0.95),
                reading_order=2,
                content="for i = 1 to n:\n    x <- x + 1",
            ),
        ],
    )
    return ir, clean_path, orig_path


VALID_SIMPLE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="220" viewBox="0 0 320 220">'
    '<line x1="40" y1="60" x2="240" y2="60" stroke="#000" stroke-width="2"/>'
    '<line x1="40" y1="150" x2="240" y2="150" stroke="#000" stroke-width="2"/>'
    '<rect x="225" y="75" width="30" height="60" fill="none" stroke="#000" stroke-width="2"/>'
    '<text x="260" y="110" font-size="14">Z2</text>'
    "</svg>"
)


def test_heuristic_routes_circuit_caption_to_l3_and_color_photo_to_l2() -> None:
    circuit = _make_circuit_crop()
    photo = _make_color_photo_crop()
    assert classify_figure_heuristic(circuit, circuit, "图 17-9 终端接负载阻抗 Z_2 的传输线") == "L3_candidate"
    assert classify_figure_heuristic(photo, photo, "图 3-1 实验台实物照片") == "L2_photo"


def test_l3_compile_and_flash_visual_diff_succeeds_and_retries_on_error(tmp_path: Path) -> None:
    ir, clean_path, orig_path = _make_page_with_figure(tmp_path)
    calls: list[dict[str, Any]] = []

    class RetryMockFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            calls.append({"user": user_prompt, "images": list(images or [])})
            if "视觉" in system_prompt or "对比" in system_prompt or "verify" in system_prompt.lower():
                return {"pass": True, "issues": []}
            # Synthesis calls: attempt 1 bad Typst/CeTZ syntax, attempt 2 valid SVG
            synth_calls = [c for c in calls if "视觉" not in c["user"] and "verify" not in c["user"].lower()]
            if len(synth_calls) == 1:
                return {"route": "L3_cetz", "code": "#broken_unclosed_syntax(("}
            return {"route": "L3_svg", "code": VALID_SIMPLE_SVG}

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False, max_l3_retries=2)
    assets = run_stage3(ir, clean_path, orig_path, tmp_path / "work", cfg, RetryMockFlash())

    assert assets["b_fig"].route == "L3_svg"
    assert assets["b_fig"].asset_path is not None and Path(assets["b_fig"].asset_path).exists()
    assert assets["b_code"].route == "L3_pseudocode"
    # Verify dual views (clean + orig) were sent to synthesis call
    assert len(calls[0]["images"]) == 2
    assert any("compile" in c["user"].lower() or "报错" in c["user"] for c in calls[1:])


def test_l3_falls_back_to_l2_after_max_2_failed_visual_checks(tmp_path: Path) -> None:
    ir, clean_path, orig_path = _make_page_with_figure(tmp_path)

    class AlwaysFailVerifyFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "verify" in system_prompt.lower() or "复核" in system_prompt:
                return {"pass": False, "issues": ["polarity +/- swapped"]}
            return {"route": "L3_svg", "code": VALID_SIMPLE_SVG}

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False, max_l3_retries=2)
    assets = run_stage3(ir, clean_path, orig_path, tmp_path / "work", cfg, AlwaysFailVerifyFlash())

    assert assets["b_fig"].route in {"L2_svg", "L2_raster"}
    assert assets["b_fig"].fallback_reason is not None
    assert "polarity" in assets["b_fig"].fallback_reason
    assert assets["b_fig"].asset_path is not None and Path(assets["b_fig"].asset_path).exists()


def test_offline_mode_forces_l2_without_calling_flash(tmp_path: Path) -> None:
    ir, clean_path, orig_path = _make_page_with_figure(tmp_path)

    class BoomFlash:
        def generate_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Flash must not be called in offline mode")

    cfg = FullCRConfig.from_env(offline=True)
    assets = run_stage3(ir, clean_path, orig_path, tmp_path / "work", cfg, BoomFlash())
    assert assets["b_fig"].route == "L2_svg"
    assert assets["b_fig"].asset_path is not None and Path(assets["b_fig"].asset_path).exists()


def test_l2_lineart_produces_transparent_background_vtracer_svg(tmp_path: Path) -> None:
    crop = _make_circuit_crop()
    labels = [FigureLabel(text="Z_2", bbox_rel=(0.65, 0.35, 0.85, 0.55))]
    asset = process_l2_figure(crop, crop, is_photo=False, in_figure_spans=labels, out_dir=tmp_path, block_id="b_fig")

    assert asset.route == "L2_svg"
    assert asset.asset_path is not None
    svg_text = Path(asset.asset_path).read_text(encoding="utf-8")
    assert "<svg" in svg_text and "<path" in svg_text
    assert len(asset.in_figure_labels) == 1
    assert asset.in_figure_labels[0].text == "Z_2"


def test_compile_l3_preview_compiles_svg_via_typst(tmp_path: Path) -> None:
    ok, png_path, err = compile_l3_preview(VALID_SIMPLE_SVG, "svg", tmp_path, "test_fig")
    assert ok is True, f"Expected compile ok, got error: {err}"
    assert png_path is not None and png_path.exists()


def test_compile_l3_preview_returns_real_utf8_typst_diagnostic_on_error(tmp_path: Path) -> None:
    """Critical #1: Typst UTF-8 box-drawing stderr must decode cleanly instead of returning None/generic message."""
    ok, png_path, err = compile_l3_preview("#broken_unclosed_syntax((", "cetz", tmp_path, "bad_fig")
    assert ok is False
    assert png_path is None
    assert "error:" in err.lower() and err != "typst compile failed"


def test_l3_flash_l2_photo_route_preserves_color_raster_and_blank_svg_triggers_retry(tmp_path: Path) -> None:
    """Important #5: Flash returning L2_photo keeps color raster; blank SVG fails edge gate before Flash verify."""
    ir, clean_path, orig_path = _make_page_with_figure(tmp_path)
    verify_calls = {"count": 0}
    blank_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="220"></svg>'

    class BlankThenPhotoFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "verify" in system_prompt.lower() or "复核" in system_prompt:
                verify_calls["count"] += 1
                return {"pass": True, "issues": []}
            if "blank" in user_prompt.lower() or "空白" in user_prompt:
                return {"route": "L2_photo", "code": ""}
            return {"route": "L3_svg", "code": blank_svg}

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False, max_l3_retries=2)
    assets = run_stage3(ir, clean_path, orig_path, tmp_path / "work_blank", cfg, BlankThenPhotoFlash())
    # Blank SVG caught locally before burning a Flash verify call
    assert verify_calls["count"] == 0
    assert assets["b_fig"].route == "L2_raster"


def test_stage3_passes_surrounding_prose_context_to_l3_synth_and_verify(tmp_path: Path) -> None:
    """Surrounding prose mentioning faded symbols (e.g. \\dot{I}_2) must be passed to both L3 synth and verify prompts."""
    ir, clean_path, orig_path = _make_page_with_figure(tmp_path)
    ir.blocks.insert(
        0,
        Block(
            id="b_prev_para",
            type="paragraph",
            bbox_norm=(0.08, 0.30, 0.28, 0.65),
            reading_order=0,
            content=r"采用以终端电压相量 $\dot{U}_2$ 和电流相量 $\dot{I}_2$ 表示入射波和反射波，如图 17-9 所示。",
        ),
    )
    for idx, b in enumerate(ir.blocks):
        b.reading_order = idx

    seen_prompts: dict[str, str] = {}

    class CapturingFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "verify" in system_prompt.lower() or "复核" in system_prompt:
                seen_prompts["verify"] = user_prompt
                return {"pass": True, "issues": []}
            seen_prompts["synth"] = user_prompt
            return {"route": "L3_svg", "code": VALID_SIMPLE_SVG}

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False, max_l3_retries=1)
    assets = run_stage3(ir, clean_path, orig_path, tmp_path / "work_ctx", cfg, CapturingFlash())
    assert assets["b_fig"].route == "L3_svg"
    assert r"\dot{I}_2" in seen_prompts.get("synth", "")
    assert r"\dot{I}_2" in seen_prompts.get("verify", "")


def test_l2_lineart_upscales_small_diagram_before_vtracer_for_crisp_details(tmp_path: Path) -> None:
    """Small L2 schematic crops (<700px) should be upscaled before binary tracing so thin circuit lines/labels stay crisp."""
    small_crop = _make_circuit_crop()  # 320x220
    asset = process_l2_figure(
        small_crop,
        small_crop,
        is_photo=False,
        in_figure_spans=[],
        out_dir=tmp_path,
        block_id="b_small",
    )
    assert asset.route == "L2_svg"
    src_traced = cv2.imread(str(tmp_path / "b_small_l2_src.png"))
    assert src_traced is not None
    assert src_traced.shape[1] >= 640



