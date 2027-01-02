from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from typer.testing import CliRunner

from fullcr.cli import app
from fullcr.config import FullCRConfig
from fullcr.pipeline import collect_input_pages, run_pipeline
from fullcr.schema import Block, PageIR, PageMeta
from fullcr.stages.s2_parse import ParserBackend


def _make_sample_page_png(path: Path, w: int = 800, h: int = 1120) -> Path:
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.putText(img, "17.5 DEMO", (100, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
    cv2.rectangle(img, (480, 360), (720, 560), (20, 20, 20), 2)
    cv2.imwrite(str(path), img)
    return path


class _CountingMockParser(ParserBackend):
    def __init__(self) -> None:
        self.calls = 0

    def parse_page(self, clean_page_path: Path, workdir: Path, page_idx: int = 0) -> PageIR:
        self.calls += 1
        eq_num = "(17-41a)" if page_idx == 0 else "(17-45)"
        return PageIR(
            page_idx=page_idx,
            page_meta=PageMeta(width_px=800, height_px=1120, aspect_ratio=800 / 1120),
            blocks=[
                Block(
                    id="b_hdr",
                    type="header",
                    bbox_norm=(0.45, 0.02, 0.92, 0.05),
                    reading_order=0,
                    content="17.5 正弦稳态下均匀传输线上的行波",
                    align="right",
                ),
                Block(
                    id="b_p1",
                    type="paragraph",
                    bbox_norm=(0.10, 0.12, 0.90, 0.22),
                    reading_order=1,
                    content=f"第 {page_idx + 1} 页测试正文内容，设终端负载阻抗为 $Z_2$。",
                ),
                Block(
                    id="b_eq1",
                    type="display_math",
                    bbox_norm=(0.12, 0.26, 0.88, 0.34),
                    reading_order=2,
                    latex=r"U = U^+ + U^-",
                    equation_number=eq_num,
                ),
                Block(
                    id="b_fig",
                    type="figure",
                    bbox_norm=(0.60, 0.36, 0.90, 0.52),
                    reading_order=3,
                    caption_block_id="b_cap",
                ),
                Block(
                    id="b_cap",
                    type="figure_caption",
                    bbox_norm=(0.60, 0.53, 0.90, 0.57),
                    reading_order=4,
                    content="图 17-9 传输线电路图",
                ),
                Block(
                    id="b_pnum",
                    type="page_number",
                    bbox_norm=(0.86, 0.94, 0.93, 0.97),
                    reading_order=5,
                    content=str(233 + page_idx),
                    align="right",
                ),
            ],
        )


SIMPLE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160" viewBox="0 0 240 160">'
    '<line x1="20" y1="40" x2="200" y2="40" stroke="#000" stroke-width="2"/>'
    '<line x1="20" y1="110" x2="200" y2="110" stroke="#000" stroke-width="2"/>'
    "</svg>"
)


def test_pipeline_single_page_runs_s3_s4_before_s5_and_produces_vector_pdf(tmp_path: Path) -> None:
    inp = _make_sample_page_png(tmp_path / "p1.png")
    out_pdf = tmp_path / "out.pdf"
    workdir = tmp_path / "work"
    parser = _CountingMockParser()

    class MockFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "verify" in system_prompt.lower() or "复核" in system_prompt:
                return {"pass": True, "issues": []}
            if "L3_svg" in system_prompt:
                return {"route": "L3_svg", "code": SIMPLE_SVG}
            return {
                "ocr_patches": [
                    {
                        "block_id": "b_eq1",
                        "field": "latex",
                        "old_value": r"U = U^+ + U^-",
                        "new_value": r"\dot{U} = \dot{U}^+ + \dot{U}^-",
                        "visual_evidence": "原书清晰印有相量点号",
                    }
                ],
                "content_annotations": [
                    {
                        "target_block_id": "b_eq1",
                        "category": "ink_obscured",
                        "note": "此处符号被黑笔涂改。",
                    }
                ],
                "reader_notes": [
                    {
                        "nearest_block_id": "b_p1",
                        "side": "left",
                        "transcribed_note": "期末必考",
                    }
                ],
            }

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    res_pdf = run_pipeline(
        inp,
        out_pdf,
        cfg,
        workdir=workdir,
        parser_backend=parser,
        flash_client=MockFlash(),
        use_neural_dewarp=False,
    )
    assert res_pdf == out_pdf and out_pdf.exists()
    p0_dir = workdir / "page_001"
    for fname in ("page_ir.json", "patched_ir.json", "audit.json", "qa_annotations.json", "page.typ", "diff_preview.png"):
        assert (p0_dir / fname).exists(), f"Missing {fname}"
    # Confirm Stage 4 safe patch made it into Stage 5 Typst source
    assert "dot(U)" in (p0_dir / "page.typ").read_text(encoding="utf-8")
    with pymupdf.open(out_pdf) as doc:
        assert doc.page_count == 1
        page = doc[0]
        assert "17.5" in page.get_text()
        assert len(list(page.annots())) == 2


def test_pipeline_offline_mode_succeeds_without_api_key(tmp_path: Path) -> None:
    inp = _make_sample_page_png(tmp_path / "p1.png")
    out_pdf = tmp_path / "offline.pdf"
    cfg = FullCRConfig.from_env(flash_api_key="", offline=True)

    res = run_pipeline(
        inp,
        out_pdf,
        cfg,
        workdir=tmp_path / "work",
        parser_backend=_CountingMockParser(),
        flash_client=None,
        use_neural_dewarp=False,
    )
    assert res.exists()
    with pymupdf.open(res) as doc:
        assert doc.page_count == 1
        assert "测试正文内容" in doc[0].get_text()


def test_pipeline_resume_skips_cached_stage1_and_stage2(tmp_path: Path) -> None:
    inp = _make_sample_page_png(tmp_path / "p1.png")
    workdir = tmp_path / "work"
    parser = _CountingMockParser()
    cfg = FullCRConfig.from_env(offline=True)

    run_pipeline(inp, tmp_path / "out1.pdf", cfg, workdir=workdir, parser_backend=parser, use_neural_dewarp=False)
    assert parser.calls == 1

    run_pipeline(
        inp,
        tmp_path / "out2.pdf",
        cfg,
        workdir=workdir,
        resume=True,
        parser_backend=parser,
        use_neural_dewarp=False,
    )
    assert parser.calls == 1
    assert (tmp_path / "out2.pdf").exists()


def test_pipeline_multipage_folder_and_scanned_pdf_unifies_page_size_and_passes_rolling_context(
    tmp_path: Path,
) -> None:
    # Build a 2-page scanned PDF
    img1 = _make_sample_page_png(tmp_path / "raw1.png", w=800, h=1120)
    img2 = _make_sample_page_png(tmp_path / "raw2.png", w=820, h=1100)
    scan_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    for p in (img1, img2):
        page = doc.new_page(width=400, height=560)
        page.insert_image(page.rect, filename=str(p))
    doc.save(scan_pdf)
    doc.close()

    qa_prompts: list[str] = []

    class CaptureFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            if "L3_svg" in system_prompt:
                return {"route": "L2", "code": ""}
            qa_prompts.append(user_prompt)
            return {"ocr_patches": [], "content_annotations": [], "reader_notes": []}

    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False, pdf_dpi=100)
    out_pdf = tmp_path / "merged.pdf"
    run_pipeline(
        scan_pdf,
        out_pdf,
        cfg,
        workdir=tmp_path / "mp_work",
        parser_backend=_CountingMockParser(),
        flash_client=CaptureFlash(),
        use_neural_dewarp=False,
    )

    with pymupdf.open(out_pdf) as merged:
        assert merged.page_count == 2
        r0, r1 = merged[0].rect, merged[1].rect
        assert abs(r0.width - r1.width) <= 1.0
        assert abs(r0.height - r1.height) <= 1.0

    # Page 2's QA prompt must receive Page 1's equation number "(17-41a)" via RollingContext
    assert len(qa_prompts) == 2
    assert "(17-41a)" in qa_prompts[1]

    # Also verify collect_input_pages works on an image directory
    folder = tmp_path / "img_dir"
    folder.mkdir()
    _make_sample_page_png(folder / "01.png")
    _make_sample_page_png(folder / "02.jpg")
    pages = collect_input_pages(folder, tmp_path / "collect_work")
    assert len(pages) == 2


def test_cli_run_command_invokes_pipeline(tmp_path: Path, monkeypatch) -> None:
    inp = _make_sample_page_png(tmp_path / "cli_in.png")
    out_pdf = tmp_path / "cli_out.pdf"
    called: dict[str, Any] = {}

    def fake_run_pipeline(input_path: Path, output_pdf: Path, config: FullCRConfig, **kwargs: Any) -> Path:
        called["input"] = input_path
        called["output"] = output_pdf
        called["offline"] = config.offline
        output_pdf.write_bytes(b"%PDF-1.4")
        return output_pdf

    monkeypatch.setattr("fullcr.cli.run_pipeline", fake_run_pipeline)
    runner = CliRunner()
    result = runner.invoke(app, ["run", str(inp), "-o", str(out_pdf), "--offline"])
    assert result.exit_code == 0, result.output
    assert called["input"] == inp
    assert called["output"] == out_pdf
    assert called["offline"] is True


def test_pipeline_online_without_api_key_raises_config_error_and_natural_sorts_folder(
    tmp_path: Path, monkeypatch
) -> None:
    """Important #7: online mode with no API key raises FlashConfigError (never silently degrades); folder uses natural numeric order; CLI respects FULLCR_OFFLINE."""
    import pytest

    from fullcr.flash_client import FlashConfigError

    folder = tmp_path / "nat_dir"
    folder.mkdir()
    for name in ("page_10.png", "page_2.png", "page_1.png"):
        _make_sample_page_png(folder / name)
    pages = collect_input_pages(folder, tmp_path / "nat_work")
    assert [p.name for p in pages] == ["page_1.png", "page_2.png", "page_10.png"]

    cfg_no_key = FullCRConfig.from_env(flash_api_key="", offline=False)
    with pytest.raises(FlashConfigError):
        run_pipeline(
            folder / "page_1.png",
            tmp_path / "fail.pdf",
            cfg_no_key,
            workdir=tmp_path / "w_err",
            parser_backend=_CountingMockParser(),
            use_neural_dewarp=False,
        )

    # CLI without --offline must preserve FULLCR_OFFLINE=1 from env
    monkeypatch.setenv("FULLCR_OFFLINE", "1")
    seen_offline: list[bool] = []

    def fake_run(input_path: Path, output_pdf: Path, config: FullCRConfig, **kwargs: Any) -> Path:
        seen_offline.append(config.offline)
        output_pdf.write_bytes(b"%PDF-1.4")
        return output_pdf

    monkeypatch.setattr("fullcr.cli.run_pipeline", fake_run)
    runner = CliRunner()
    res = runner.invoke(app, ["run", str(folder / "page_1.png"), "-o", str(tmp_path / "env_off.pdf")])
    assert res.exit_code == 0, res.output
    assert seen_offline == [True]


def test_parse_page_range_and_pdf_page_selection_with_progress_callback(tmp_path: Path, monkeypatch) -> None:
    """Multi-page PDF supports --pages selection (e.g. '2, 4-5') and emits structured progress_cb events."""
    from fullcr.pipeline import parse_page_range

    assert parse_page_range("2, 4-5", 10) == [1, 3, 4]
    assert parse_page_range("1-3", 2) == [0, 1]
    assert parse_page_range("", 4) == [0, 1, 2, 3]

    # Build a 5-page PDF
    scan_pdf = tmp_path / "five_pages.pdf"
    doc = pymupdf.open()
    for i in range(5):
        img = _make_sample_page_png(tmp_path / f"pg_{i}.png", w=600, h=840)
        page = doc.new_page(width=400, height=560)
        page.insert_image(page.rect, filename=str(img))
    doc.save(scan_pdf)
    doc.close()

    events: list[dict[str, Any]] = []
    cfg = FullCRConfig.from_env(offline=True, pdf_dpi=72)
    out_pdf = tmp_path / "subset.pdf"
    run_pipeline(
        scan_pdf,
        out_pdf,
        cfg,
        workdir=tmp_path / "subset_work",
        pages="2, 4-5",
        progress_cb=events.append,
        parser_backend=_CountingMockParser(),
        use_neural_dewarp=False,
    )
    with pymupdf.open(out_pdf) as out_doc:
        assert out_doc.page_count == 3
    stages = {e["stage"] for e in events}
    assert {"stage1", "stage2", "stage3_4", "stage5", "stage6", "done"} <= stages

    # CLI forwards --pages cleanly
    seen_pages: list[str | None] = []

    def fake_run(input_path: Path, output_pdf: Path, config: FullCRConfig, **kwargs: Any) -> Path:
        seen_pages.append(kwargs.get("pages"))
        output_pdf.write_bytes(b"%PDF-1.4")
        return output_pdf

    monkeypatch.setattr("fullcr.cli.run_pipeline", fake_run)
    runner = CliRunner()
    res = runner.invoke(app, ["run", str(scan_pdf), "-o", str(tmp_path / "cli_sub.pdf"), "--offline", "--pages", "1-2"])
    assert res.exit_code == 0, res.output
    assert seen_pages == ["1-2"]


def test_pipeline_batches_s1_before_s2_and_resume_reuses_s3_s4_flash_cache(tmp_path: Path) -> None:
    """Phase A runs all S1 before batched S2; --resume reuses cached S1/S2/S3/S4 without calling Flash again."""
    folder = tmp_path / "batch_dir"
    folder.mkdir()
    _make_sample_page_png(folder / "01.png")
    _make_sample_page_png(folder / "02.png")

    order_log: list[str] = []

    class BatchTrackingParser(_CountingMockParser):
        def parse_pages(self, items: list[tuple[Path, Path, int]]) -> list[PageIR]:
            order_log.append(f"s2_batch:{len(items)}")
            return [self.parse_page(p, w, idx) for p, w, idx in items]

    flash_calls = {"count": 0}

    class CountingFlash:
        def generate_json(self, system_prompt: str, user_prompt: str, images: list[Path] | None = None, max_image_side: int = 1024) -> dict[str, Any]:
            flash_calls["count"] += 1
            if "L3_svg" in system_prompt:
                return {"route": "L2", "code": ""}
            return {"ocr_patches": [], "content_annotations": [], "reader_notes": []}

    workdir = tmp_path / "batch_work"
    cfg = FullCRConfig.from_env(flash_api_key="dummy", offline=False)
    parser = BatchTrackingParser()
    run_pipeline(
        folder,
        tmp_path / "out1.pdf",
        cfg,
        workdir=workdir,
        parser_backend=parser,
        flash_client=CountingFlash(),
        use_neural_dewarp=False,
    )
    assert order_log == ["s2_batch:2"]
    first_flash_calls = flash_calls["count"]
    assert first_flash_calls >= 2

    # Second run with resume=True must reuse cached S1, S2, S3, and S4 (zero new parser or Flash calls)
    run_pipeline(
        folder,
        tmp_path / "out2.pdf",
        cfg,
        workdir=workdir,
        resume=True,
        parser_backend=parser,
        flash_client=CountingFlash(),
        use_neural_dewarp=False,
    )
    assert parser.calls == 2
    assert flash_calls["count"] == first_flash_calls
    assert (tmp_path / "out2.pdf").exists()



