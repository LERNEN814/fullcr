from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from fullcr import __version__
from fullcr.config import FullCRConfig
from fullcr.pipeline import run_pipeline


app = typer.Typer(
    name="fullcr",
    help="FullCR: local-first book-photo to high-fidelity selectable vector PDF converter.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """FullCR CLI entrypoint."""


@app.command("version")
def version_cmd() -> None:
    """Print FullCR version."""
    typer.echo(f"fullcr {__version__}")


@app.command("run")
def run_cmd(
    input_path: Path = typer.Argument(..., exists=True, help="Input page image, image folder, or scanned PDF."),
    output: Path = typer.Option(..., "-o", "--output", help="Destination vector PDF file path."),
    offline: Optional[bool] = typer.Option(
        None,
        "--offline/--online",
        help="Run strictly offline (L3 degrades to L2, skips Flash QA). Defaults to FULLCR_OFFLINE env.",
    ),
    workdir: Optional[Path] = typer.Option(None, "--workdir", help="Directory for stage artifacts and cache."),
    resume: bool = typer.Option(False, "--resume", help="Reuse cached Stage 1/2 outputs in workdir."),
    keep_workdir: bool = typer.Option(True, "--keep-workdir/--clean-workdir", help="Retain intermediate artifacts."),
    no_dewarp: bool = typer.Option(False, "--no-dewarp", help="Skip neural UVDoc dewarping (useful for flat scans)."),
    pages: Optional[str] = typer.Option(None, "-p", "--pages", help="1-indexed PDF/folder page range (e.g. '1-3, 5')."),
    mineru_backend: Optional[str] = typer.Option(None, "--mineru-backend", help="Override MinerU backend mode."),
) -> None:
    """Convert real book photos into high-fidelity vector PDFs with dual-track native annotations."""
    overrides: dict = {}
    if offline is not None:
        overrides["offline"] = offline
    if mineru_backend:
        overrides["mineru_backend"] = mineru_backend
    cfg = FullCRConfig.from_env(**overrides)

    result = run_pipeline(
        input_path=input_path,
        output_pdf=output,
        config=cfg,
        workdir=workdir,
        resume=resume,
        keep_workdir=keep_workdir,
        pages=pages,
        use_neural_dewarp=not no_dewarp,
    )
    resolved_work = workdir.resolve() if workdir else (output.resolve().parent / f".{output.stem}_fullcr_work")
    typer.echo(f"FullCR completed: {result}")
    if keep_workdir:
        typer.echo(f"Artifacts saved in: {resolved_work}")


@app.command("ui")
def ui_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Local bind host (default 127.0.0.1)."),
    port: int = typer.Option(8765, "--port", help="Local HTTP port for Web UI."),
    jobs_dir: Path = typer.Option(Path("out/webui_jobs"), "--jobs-dir", help="Directory to store Web UI job artifacts."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open Web UI automatically in the default browser."),
) -> None:
    """Launch the local FullCR Web UI for selecting files, previewing diffs, and exporting vector PDFs."""
    import threading
    import time
    import webbrowser

    import uvicorn

    from fullcr.web import create_app

    web_app = create_app(jobs_dir=jobs_dir)
    url = f"http://{host}:{port}"
    typer.echo(f"FullCR Local Web UI running at {url} (jobs dir: {jobs_dir.resolve()})")
    if open_browser:
        threading.Thread(
            target=lambda: (time.sleep(1.0), webbrowser.open(url)),
            daemon=True,
        ).start()
    uvicorn.run(web_app, host=host, port=port, log_level="info")

