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


def _simple_fake_runner(
    input_path: Path,
    output_pdf: Path,
    config: Any,
    workdir: Path | None = None,
    **kwargs: Any,
) -> Path:
    assert workdir is not None
    p1 = workdir / "page_001"
    p1.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    pg = doc.new_page(width=524, height=720)
    pg.insert_text(pymupdf.Point(50, 80), "Vector PDF")
    doc.save(output_pdf)
    doc.close()
    (p1 / "diff_preview.png").write_bytes(_make_png_bytes(400, 300))
    (p1 / "audit.json").write_text("[]", encoding="utf-8")
    (p1 / "qa_annotations.json").write_text("{}", encoding="utf-8")
    (p1 / "figures_resolved.json").write_text("{}", encoding="utf-8")
    (p1 / "page.typ").write_text("// typ\n", encoding="utf-8")
    return output_pdf


def _wait_job(client: TestClient, job_id: str) -> dict[str, Any]:
    for _ in range(100):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in {"completed", "failed"}:
            return st
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not finish in time")


def test_web_ui_chinese_filename_export_zip_and_pdf_headers(tmp_path: Path) -> None:
    """Chinese upload filenames must not crash export-zip or pdf downloads with latin-1 UnicodeEncodeError."""
    from fullcr.web import create_app

    app = create_app(jobs_dir=tmp_path / "jobs_zh", runner_fn=_simple_fake_runner)
    client = TestClient(app)

    r_create = client.post(
        "/api/jobs",
        files=[("files", ("大学物理期末_第71页.png", _make_png_bytes(), "image/png"))],
        data={"mode": "offline"},
    )
    assert r_create.status_code == 200
    job_id = r_create.json()["job_id"]
    st = _wait_job(client, job_id)
    assert st["status"] == "completed"

    r_zip = client.get(f"/api/jobs/{job_id}/export-zip")
    assert r_zip.status_code == 200
    assert "UTF-8''" in r_zip.headers.get("content-disposition", "")
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        assert any(n.endswith(".pdf") for n in zf.namelist())

    r_pdf = client.get(f"/api/jobs/{job_id}/pdf?download=1")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")


def test_web_ui_serializes_concurrent_jobs_and_blocks_deleting_running_job(tmp_path: Path) -> None:
    """Web UI must serialize GPU pipeline executions (max_active == 1) and return 409 when deleting a running job."""
    import threading

    from fullcr.web import create_app

    gate = threading.Event()
    started = threading.Event()
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def slow_runner(
        input_path: Path,
        output_pdf: Path,
        config: Any,
        workdir: Path | None = None,
        **kwargs: Any,
    ) -> Path:
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        started.set()
        gate.wait(timeout=5.0)
        try:
            return _simple_fake_runner(input_path, output_pdf, config, workdir=workdir, **kwargs)
        finally:
            with state_lock:
                active -= 1

    app = create_app(jobs_dir=tmp_path / "jobs_serial", runner_fn=slow_runner)
    client = TestClient(app)

    r1 = client.post("/api/jobs", files=[("files", ("a.png", _make_png_bytes(), "image/png"))], data={"mode": "offline"})
    r2 = client.post("/api/jobs", files=[("files", ("b.png", _make_png_bytes(), "image/png"))], data={"mode": "offline"})
    jid1, jid2 = r1.json()["job_id"], r2.json()["job_id"]

    assert started.wait(timeout=2.0)
    # Deleting an active/running job must be rejected with 409 Conflict
    r_del_running = client.delete(f"/api/jobs/{jid1}")
    assert r_del_running.status_code == 409

    gate.set()
    assert _wait_job(client, jid1)["status"] == "completed"
    assert _wait_job(client, jid2)["status"] == "completed"
    assert max_active == 1


def test_web_ui_persists_completed_jobs_across_server_restart(tmp_path: Path) -> None:
    """Completed jobs saved to jobs_dir must reload cleanly when create_app() starts a new server instance."""
    from fullcr.web import create_app

    jobs_root = tmp_path / "jobs_persist"
    app1 = create_app(jobs_dir=jobs_root, runner_fn=_simple_fake_runner)
    c1 = TestClient(app1)
    r = c1.post("/api/jobs", files=[("files", ("persisted.png", _make_png_bytes(), "image/png"))], data={"mode": "offline"})
    job_id = r.json()["job_id"]
    assert _wait_job(c1, job_id)["status"] == "completed"

    # Simulate server restart with a fresh FastAPI instance on the same jobs_dir
    app2 = create_app(jobs_dir=jobs_root, runner_fn=_simple_fake_runner)
    c2 = TestClient(app2)
    listed = c2.get("/api/jobs").json()
    assert any(j["job_id"] == job_id and j["status"] == "completed" for j in listed)
    r_pdf = c2.get(f"/api/jobs/{job_id}/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")


def test_web_ui_enforces_upload_size_limit_and_frontend_exposes_figure_routing_audit(tmp_path: Path) -> None:
    """Oversized uploads return 413; frontend HTML renders figure routing & avoids post-completion polling leak."""
    from fullcr.web import create_app

    app = create_app(jobs_dir=tmp_path / "jobs_lim", runner_fn=_simple_fake_runner, max_upload_bytes=1024)
    client = TestClient(app)
    r_big = client.post(
        "/api/jobs",
        files=[("files", ("huge.png", b"\x89PNG" + b"0" * 2048, "image/png"))],
        data={"mode": "offline"},
    )
    assert r_big.status_code == 413

    html = client.get("/").text
    assert "figures" in html
    assert "插图矢量化路由" in html
    assert "已跳过/拒绝" in html

