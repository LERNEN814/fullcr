from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from fastapi.testclient import TestClient


def _make_png_bytes(w: int = 400, h: int = 560) -> bytes:
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.putText(img, "WEB TEST", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_web_ui_upload_progress_preview_and_export_pdf_and_zip(tmp_path: Path) -> None:
    """Full local Web UI workflow: config -> upload -> background job + progress -> diff/QA/PDF/ZIP export -> delete."""
    from fullcr.web import create_app

    def fake_runner(
        input_path: Path,
        output_pdf: Path,
        config: Any,
        workdir: Path | None = None,
        pages: str | None = None,
        progress_cb: Any = None,
        use_neural_dewarp: bool = True,
        **kwargs: Any,
    ) -> Path:
        assert workdir is not None
        if progress_cb:
            progress_cb({"stage": "stage1", "page": 1, "total_pages": 1, "message": "展平与去底"})
            progress_cb({"stage": "stage5", "page": 1, "total_pages": 1, "message": "Typst 矢量编译"})
        p1 = workdir / "page_001"
        (p1 / "figures").mkdir(parents=True, exist_ok=True)
        # Write realistic PDF, diff preview, audit, QA, Typst, and SVG artifacts
        doc = pymupdf.open()
        pg = doc.new_page(width=524, height=720)
        pg.insert_text(pymupdf.Point(50, 80), "FullCR Web UI Vector Output")
        doc.save(output_pdf)
        doc.close()

        (p1 / "diff_preview.png").write_bytes(_make_png_bytes(600, 400))
        (p1 / "audit.json").write_text(
            json.dumps([{"block_id": "b_001", "field": "content", "status": "applied", "visual_evidence": "OCR fix"}], ensure_ascii=False),
            encoding="utf-8",
        )
        (p1 / "qa_annotations.json").write_text(
            json.dumps(
                {
                    "ocr_patches": [],
                    "content_annotations": [
                        {"target_block_id": "b_001", "category": "ink_obscured", "note": "笔迹遮挡已标注"}
                    ],
                    "reader_notes": [],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (p1 / "figures_resolved.json").write_text("{}", encoding="utf-8")
        (p1 / "page.typ").write_text("// typst src\n", encoding="utf-8")
        (p1 / "figures" / "b_001_l3.svg").write_text("<svg></svg>", encoding="utf-8")
        if progress_cb:
            progress_cb({"stage": "done", "page": 1, "total_pages": 1, "message": "完成"})
        return output_pdf

    app = create_app(jobs_dir=tmp_path / "jobs", runner_fn=fake_runner)
    client = TestClient(app)

    # 1) Index page renders HTML UI
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "FullCR" in r_home.text

    # 2) Config endpoint never exposes raw API key
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    assert "flash_api_key" not in cfg_data
    assert "has_env_api_key" in cfg_data

    # 3) Reject unsupported file upload
    r_bad = client.post(
        "/api/jobs",
        files=[("files", ("malware.exe", b"MZ", "application/octet-stream"))],
        data={"mode": "offline"},
    )
    assert r_bad.status_code == 400

    # 4) Upload valid PNG image and wait for job completion
    r_create = client.post(
        "/api/jobs",
        files=[("files", ("exam_p1.png", _make_png_bytes(), "image/png"))],
        data={"mode": "offline", "pages": "1", "use_neural_dewarp": "true"},
    )
    assert r_create.status_code == 200, r_create.text
    job_id = r_create.json()["job_id"]

    status_data: dict[str, Any] = {}
    for _ in range(50):
        r_st = client.get(f"/api/jobs/{job_id}")
        assert r_st.status_code == 200
        status_data = r_st.json()
        if status_data["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert status_data["status"] == "completed", status_data
    assert status_data["result"]["page_count"] == 1
    assert status_data["result"]["pages"][0]["qa_count"] == 1
    assert status_data["result"]["pages"][0]["patch_count"] == 1

    # 5) Download PDF, diff PNG, QA JSON, and export ZIP
    r_pdf = client.get(f"/api/jobs/{job_id}/pdf?download=1")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"].startswith("application/pdf")
    assert "attachment" in r_pdf.headers.get("content-disposition", "")
    assert r_pdf.content.startswith(b"%PDF")

    r_diff = client.get(f"/api/jobs/{job_id}/pages/1/diff")
    assert r_diff.status_code == 200
    assert r_diff.headers["content-type"].startswith("image/png")

    r_qa = client.get(f"/api/jobs/{job_id}/pages/1/qa")
    assert r_qa.status_code == 200
    assert r_qa.json()["qa_annotations"]["content_annotations"][0]["category"] == "ink_obscured"

    r_zip = client.get(f"/api/jobs/{job_id}/export-zip")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        names = set(zf.namelist())
        assert any(n.endswith(".pdf") for n in names)
        assert "page_001/audit.json" in names
        assert "page_001/qa_annotations.json" in names
        assert "page_001/page.typ" in names

    # 6) Reject invalid job IDs (path traversal guard) and allow clean delete
    assert client.get("/api/jobs/../../etc").status_code in {400, 404}
    r_del = client.delete(f"/api/jobs/{job_id}")
    assert r_del.status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
