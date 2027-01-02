from __future__ import annotations

import io
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from fullcr import __version__
from fullcr.config import FullCRConfig
from fullcr.pipeline import _IMAGE_EXTS, run_pipeline

_JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")
_ALLOWED_EXTS = _IMAGE_EXTS | {".pdf"}
_STAGE_WEIGHTS = {
    "queued": 0.0,
    "init": 0.04,
    "stage1": 0.16,
    "stage2": 0.36,
    "stage3_4": 0.68,
    "stage5": 0.86,
    "stage6": 0.95,
    "done": 1.0,
}


@dataclass
class JobState:
    job_id: str
    status: str = "queued"  # queued | running | completed | failed
    created_at: str = ""
    started_monotonic: float = 0.0
    elapsed_sec: float = 0.0
    input_names: list[str] = field(default_factory=list)
    mode: str = "offline"
    pages_spec: str = ""
    use_neural_dewarp: bool = True
    progress: dict[str, Any] = field(
        default_factory=lambda: {"stage": "queued", "page": 0, "total_pages": 0, "message": "排队中…", "percent": 0}
    )
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    result: dict[str, Any] | None = None
    job_dir: Path | None = None
    output_pdf: Path | None = None
    workdir: Path | None = None
    output_filename: str = "fullcr_output.pdf"

    def to_public_dict(self) -> dict[str, Any]:
        elapsed = self.elapsed_sec
        if self.status == "running" and self.started_monotonic > 0:
            elapsed = round(time.monotonic() - self.started_monotonic, 1)
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "elapsed_sec": elapsed,
            "input_names": list(self.input_names),
            "mode": self.mode,
            "pages_spec": self.pages_spec,
            "use_neural_dewarp": self.use_neural_dewarp,
            "progress": dict(self.progress),
            "logs": list(self.logs[-40:]),
            "error": self.error,
            "output_filename": self.output_filename,
            "result": self.result,
        }


def _safe_filename(name: str, fallback: str) -> str:
    base = Path(name or fallback).name
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base).strip(" .")
    return cleaned or fallback


def _validate_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format.")
    return job_id


def _content_disposition_header(disposition: str, filename: str, ascii_fallback: str = "download") -> str:
    """Build an RFC 5987 Content-Disposition header safe for non-ASCII (e.g. CJK) filenames."""
    ascii_clean = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._")
    if not ascii_clean:
        ascii_clean = ascii_fallback
    elif "." not in ascii_clean and "." in filename:
        ascii_clean = f"{ascii_clean}{Path(filename).suffix}"
    encoded = quote(filename, safe="")
    return f'{disposition}; filename="{ascii_clean}"; filename*=UTF-8\'\'{encoded}'


def _load_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _save_job_meta(state: JobState) -> None:
    if state.job_dir is None or not state.job_dir.exists():
        return
    meta_path = state.job_dir / "job_meta.json"
    tmp_path = state.job_dir / "job_meta.json.tmp"
    payload = state.to_public_dict()
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(meta_path)
    except OSError:
        return


def _load_persisted_jobs(root_jobs: Path) -> list[JobState]:
    loaded: list[JobState] = []
    if not root_jobs.is_dir():
        return loaded
    for child in sorted(root_jobs.iterdir()):
        if not child.is_dir() or not _JOB_ID_RE.match(child.name):
            continue
        meta_path = child / "job_meta.json"
        raw = _load_json_safe(meta_path, None)
        if not isinstance(raw, dict):
            continue
        status = str(raw.get("status", "failed"))
        error = raw.get("error")
        if status in {"queued", "running"}:
            status = "failed"
            error = error or "任务因服务重启中断，请重新提交。"
        out_pdf = child / "output.pdf"
        work_dir = child / "work"
        result = raw.get("result")
        if status == "completed" and not out_pdf.exists():
            status = "failed"
            error = "输出 PDF 文件已丢失。"
            result = None
        loaded.append(
            JobState(
                job_id=child.name,
                status=status,
                created_at=str(raw.get("created_at", "")),
                elapsed_sec=float(raw.get("elapsed_sec", 0.0) or 0.0),
                input_names=list(raw.get("input_names") or []),
                mode=str(raw.get("mode", "offline")),
                pages_spec=str(raw.get("pages_spec", "")),
                use_neural_dewarp=bool(raw.get("use_neural_dewarp", True)),
                progress=dict(raw.get("progress") or {"stage": status, "page": 0, "total_pages": 0, "message": status, "percent": 100 if status == "completed" else 0}),
                logs=list(raw.get("logs") or []),
                error=str(error) if error is not None else None,
                result=result if isinstance(result, dict) else None,
                job_dir=child.resolve(),
                output_pdf=out_pdf.resolve(),
                workdir=work_dir.resolve(),
                output_filename=str(raw.get("output_filename") or "fullcr_output.pdf"),
            )
        )
    loaded.sort(key=lambda s: s.created_at)
    return loaded


def _build_job_result(job_id: str, output_pdf: Path, workdir: Path) -> dict[str, Any]:
    pages_summary: list[dict[str, Any]] = []
    total_patches = 0
    total_qa = 0
    total_reader = 0
    total_drawings = 0

    with pymupdf.open(output_pdf) as doc:
        page_count = doc.page_count
        for idx in range(page_count):
            pg = doc[idx]
            pdir = workdir / f"page_{idx + 1:03d}"
            audit = _load_json_safe(pdir / "audit.json", [])
            qa = _load_json_safe(pdir / "qa_annotations.json", {})
            applied_patches = sum(1 for a in audit if isinstance(a, dict) and a.get("status") == "applied")
            qa_count = len(qa.get("content_annotations") or []) if isinstance(qa, dict) else 0
            reader_count = len(qa.get("reader_notes") or []) if isinstance(qa, dict) else 0
            drawings_count = len(pg.get_drawings())
            images_count = len(pg.get_images())

            total_patches += applied_patches
            total_qa += qa_count
            total_reader += reader_count
            total_drawings += drawings_count

            pages_summary.append(
                {
                    "page_num": idx + 1,
                    "width_pt": round(float(pg.rect.width), 1),
                    "height_pt": round(float(pg.rect.height), 1),
                    "drawings_count": drawings_count,
                    "images_count": images_count,
                    "patch_count": applied_patches,
                    "qa_count": qa_count,
                    "reader_note_count": reader_count,
                    "diff_url": f"/api/jobs/{job_id}/pages/{idx + 1}/diff" if (pdir / "diff_preview.png").exists() else None,
                    "qa_url": f"/api/jobs/{job_id}/pages/{idx + 1}/qa",
                }
            )

    return {
        "page_count": page_count,
        "total_patches": total_patches,
        "total_qa": total_qa,
        "total_reader_notes": total_reader,
        "total_drawings": total_drawings,
        "pdf_url": f"/api/jobs/{job_id}/pdf",
        "download_url": f"/api/jobs/{job_id}/pdf?download=1",
        "zip_url": f"/api/jobs/{job_id}/export-zip",
        "pages": pages_summary,
    }


def create_app(
    jobs_dir: Path | None = None,
    runner_fn: Callable[..., Path] | None = None,
    max_upload_bytes: int = 200 * 1024 * 1024,
    max_concurrent_jobs: int = 1,
) -> FastAPI:
    """Build the local FullCR FastAPI web application."""
    root_jobs = (jobs_dir or Path("./out/webui_jobs")).resolve()
    root_jobs.mkdir(parents=True, exist_ok=True)
    active_runner = runner_fn or run_pipeline
    static_index = Path(__file__).parent / "static" / "index.html"

    app = FastAPI(title="FullCR Local Studio", version=__version__)
    lock = threading.Lock()
    exec_semaphore = threading.Semaphore(max(1, max_concurrent_jobs))
    jobs: dict[str, JobState] = {}
    job_order: list[str] = []
    for persisted in _load_persisted_jobs(root_jobs):
        jobs[persisted.job_id] = persisted
        job_order.append(persisted.job_id)

    def _get_job(job_id: str) -> JobState:
        _validate_job_id(job_id)
        with lock:
            st = jobs.get(job_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return st

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        if not static_index.exists():
            raise HTTPException(status_code=500, detail="Frontend index.html missing.")
        return HTMLResponse(static_index.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/config")
    def get_public_config() -> dict[str, Any]:
        cfg = FullCRConfig.from_env()
        return {
            "version": __version__,
            "offline": cfg.offline,
            "flash_base_url": cfg.flash_base_url,
            "flash_model": cfg.flash_model,
            "has_env_api_key": bool(cfg.flash_api_key),
            "device": cfg.device,
            "mineru_backend": cfg.mineru_backend,
        }

    @app.get("/api/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        with lock:
            return [jobs[jid].to_public_dict() for jid in reversed(job_order) if jid in jobs]

    @app.post("/api/jobs")
    async def create_job(
        files: list[UploadFile] = File(...),
        mode: str = Form("offline"),
        pages: str = Form(""),
        use_neural_dewarp: bool = Form(True),
        flash_api_key: str = Form(""),
        flash_base_url: str = Form(""),
        flash_model: str = Form(""),
    ) -> JSONResponse:
        if not files:
            raise HTTPException(status_code=400, detail="请至少选择一个本地文件。")

        normalized_mode = mode.strip().lower()
        if normalized_mode not in {"offline", "online"}:
            raise HTTPException(status_code=400, detail="mode 必须为 offline 或 online。")

        # Validate extensions and stream-read with upload size cap before saving
        prepared_files: list[tuple[str, bytes]] = []
        chunk_size = 1024 * 1024
        for idx, uf in enumerate(files):
            safe_name = _safe_filename(uf.filename or f"upload_{idx + 1}.png", f"upload_{idx + 1}.png")
            suffix = Path(safe_name).suffix.lower()
            if suffix not in _ALLOWED_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的文件格式 {suffix or '(无扩展名)'}，仅支持 JPG/PNG/WEBP/BMP/TIFF 或 PDF。",
                )
            chunks: list[bytes] = []
            total_bytes = 0
            while True:
                chunk = await uf.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件过大：{safe_name} 超过上限 {max_upload_bytes // (1024 * 1024) or 1} MB。",
                    )
                chunks.append(chunk)
            content = b"".join(chunks)
            if not content:
                raise HTTPException(status_code=400, detail=f"文件为空：{safe_name}")
            prepared_files.append((safe_name, content))

        if len(prepared_files) > 1 and any(Path(n).suffix.lower() == ".pdf" for n, _ in prepared_files):
            raise HTTPException(status_code=400, detail="批量上传多文件时请仅选择图片；PDF 文件请单次上传并指定页码范围。")

        overrides: dict[str, Any] = {"offline": normalized_mode == "offline"}
        if flash_api_key.strip():
            overrides["flash_api_key"] = flash_api_key.strip()
        if flash_base_url.strip():
            overrides["flash_base_url"] = flash_base_url.strip()
        if flash_model.strip():
            overrides["flash_model"] = flash_model.strip()
        cfg = FullCRConfig.from_env(**overrides)

        if not cfg.offline and not cfg.flash_api_key:
            raise HTTPException(
                status_code=400,
                detail="在线模式需要配置 Flash API Key（可在前端填写或通过环境变量 FULLCR_FLASH_API_KEY 提供）。",
            )

        job_id = uuid.uuid4().hex[:12]
        job_dir = (root_jobs / job_id).resolve()
        in_dir = job_dir / "input"
        work_dir = job_dir / "work"
        in_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for idx, (safe_name, data) in enumerate(prepared_files):
            dest = in_dir / (f"{idx + 1:03d}_{safe_name}" if len(prepared_files) > 1 else safe_name)
            dest.write_bytes(data)
            saved_paths.append(dest)

        input_target = saved_paths[0] if len(saved_paths) == 1 else in_dir
        stem = Path(prepared_files[0][0]).stem if len(prepared_files) == 1 else f"fullcr_batch_{len(prepared_files)}pages"
        out_name = f"{stem}_fullcr.pdf"
        out_pdf = job_dir / "output.pdf"

        state = JobState(
            job_id=job_id,
            status="queued",
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            input_names=[n for n, _ in prepared_files],
            mode=normalized_mode,
            pages_spec=pages.strip(),
            use_neural_dewarp=use_neural_dewarp,
            job_dir=job_dir,
            output_pdf=out_pdf,
            workdir=work_dir,
            output_filename=out_name,
        )
        with lock:
            jobs[job_id] = state
            job_order.append(job_id)
            _save_job_meta(state)

        def _worker() -> None:
            with exec_semaphore:
                with lock:
                    state.status = "running"
                    state.started_monotonic = time.monotonic()
                    state.logs.append("任务已启动")
                    _save_job_meta(state)

                def _on_progress(ev: dict[str, Any]) -> None:
                    stage = str(ev.get("stage", "running"))
                    page = int(ev.get("page", 0) or 0)
                    total = max(1, int(ev.get("total_pages", 1) or 1))
                    msg = str(ev.get("message", ""))
                    base_w = _STAGE_WEIGHTS.get(stage, 0.5)
                    # Blend per-page progress smoothly inside stage ranges
                    if stage in {"stage1", "stage2"}:
                        pct = int(min(45, (0.05 + 0.40 * ((page - 1 + (0.5 if stage == "stage1" else 1.0)) / total)) * 100))
                    elif stage in {"stage3_4", "stage5", "stage6"}:
                        sub = {"stage3_4": 0.45, "stage5": 0.80, "stage6": 0.96}[stage]
                        pct = int(min(98, (0.45 + 0.53 * ((page - 1 + sub) / total)) * 100))
                    else:
                        pct = int(base_w * 100)
                    with lock:
                        state.progress = {
                            "stage": stage,
                            "page": page,
                            "total_pages": total,
                            "message": msg,
                            "percent": max(state.progress.get("percent", 0), pct),
                        }
                        if msg:
                            state.logs.append(msg)

                try:
                    active_runner(
                        input_path=input_target,
                        output_pdf=out_pdf,
                        config=cfg,
                        workdir=work_dir,
                        keep_workdir=True,
                        pages=pages.strip() or None,
                        progress_cb=_on_progress,
                        use_neural_dewarp=use_neural_dewarp,
                    )
                    result_summary = _build_job_result(job_id, out_pdf, work_dir)
                    with lock:
                        state.status = "completed"
                        state.elapsed_sec = round(time.monotonic() - state.started_monotonic, 1)
                        state.progress = {
                            "stage": "done",
                            "page": result_summary["page_count"],
                            "total_pages": result_summary["page_count"],
                            "message": "转换完成，可预览与导出矢量 PDF",
                            "percent": 100,
                        }
                        state.result = result_summary
                        _save_job_meta(state)
                except Exception as exc:  # noqa: BLE001 - capture any pipeline failure into job status
                    with lock:
                        state.status = "failed"
                        state.elapsed_sec = round(time.monotonic() - state.started_monotonic, 1)
                        state.error = str(exc)
                        state.logs.append(f"错误：{exc}")
                        _save_job_meta(state)

        threading.Thread(target=_worker, name=f"fullcr-job-{job_id}", daemon=True).start()
        return JSONResponse(state.to_public_dict())

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        return _get_job(job_id).to_public_dict()

    @app.get("/api/jobs/{job_id}/pdf")
    def get_job_pdf(job_id: str, download: int = Query(0)) -> FileResponse:
        st = _get_job(job_id)
        if st.status != "completed" or not st.output_pdf or not st.output_pdf.exists():
            raise HTTPException(status_code=404, detail="Output PDF not ready.")
        disposition = "attachment" if download else "inline"
        return FileResponse(
            path=st.output_pdf,
            media_type="application/pdf",
            filename=st.output_filename,
            content_disposition_type=disposition,
        )

    @app.get("/api/jobs/{job_id}/pages/{page_num}/diff")
    def get_page_diff(job_id: str, page_num: int) -> FileResponse:
        st = _get_job(job_id)
        if page_num < 1 or not st.workdir:
            raise HTTPException(status_code=400, detail="Invalid page number.")
        diff_path = st.workdir / f"page_{page_num:03d}" / "diff_preview.png"
        if not diff_path.exists():
            raise HTTPException(status_code=404, detail="Diff preview not found.")
        return FileResponse(path=diff_path, media_type="image/png")

    @app.get("/api/jobs/{job_id}/pages/{page_num}/qa")
    def get_page_qa(job_id: str, page_num: int) -> dict[str, Any]:
        st = _get_job(job_id)
        if page_num < 1 or not st.workdir:
            raise HTTPException(status_code=400, detail="Invalid page number.")
        pdir = st.workdir / f"page_{page_num:03d}"
        if not pdir.exists():
            raise HTTPException(status_code=404, detail="Page artifacts not found.")
        return {
            "page_num": page_num,
            "audit": _load_json_safe(pdir / "audit.json", []),
            "qa_annotations": _load_json_safe(pdir / "qa_annotations.json", {}),
            "figures": _load_json_safe(pdir / "figures_resolved.json", {}),
        }

    @app.get("/api/jobs/{job_id}/export-zip")
    def export_job_zip(job_id: str) -> StreamingResponse:
        st = _get_job(job_id)
        if st.status != "completed" or not st.output_pdf or not st.output_pdf.exists() or not st.workdir:
            raise HTTPException(status_code=404, detail="Job output not ready.")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(st.output_pdf, arcname=st.output_filename)
            for pdir in sorted(st.workdir.glob("page_*")):
                if not pdir.is_dir():
                    continue
                for rel_name in ("audit.json", "qa_annotations.json", "page.typ", "diff_preview.png"):
                    fpath = pdir / rel_name
                    if fpath.exists():
                        zf.write(fpath, arcname=f"{pdir.name}/{rel_name}")
                fig_dir = pdir / "figures"
                if fig_dir.is_dir():
                    for svg in sorted(fig_dir.glob("*.svg")):
                        zf.write(svg, arcname=f"{pdir.name}/figures/{svg.name}")
        buf.seek(0)
        zip_name = f"{Path(st.output_filename).stem}_bundle.zip"
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={
                "Content-Disposition": _content_disposition_header(
                    "attachment", zip_name, ascii_fallback="fullcr_bundle.zip"
                )
            },
        )

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, str]:
        _validate_job_id(job_id)
        with lock:
            st = jobs.get(job_id)
            if st is None:
                raise HTTPException(status_code=404, detail="Job not found.")
            if st.status in {"queued", "running"}:
                raise HTTPException(status_code=409, detail="任务正在排队或运行中，暂不可删除。")
            jobs.pop(job_id, None)
            if job_id in job_order:
                job_order.remove(job_id)
        if st.job_dir and st.job_dir.exists():
            shutil.rmtree(st.job_dir, ignore_errors=True)
        return {"deleted": job_id}

    return app
