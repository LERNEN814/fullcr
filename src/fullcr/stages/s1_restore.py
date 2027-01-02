from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from PIL import Image

from fullcr.config import FullCRConfig

logger = logging.getLogger(__name__)


@dataclass
class RestoreOutputs:
    dewarped_orig_path: Path
    clean_page_path: Path
    handwriting_mask_path: Path
    width_px: int
    height_px: int
    crop_box_px: tuple[int, int, int, int]


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    buf.tofile(str(path))


def _trace_spine_crease(
    gray: np.ndarray,
    search_lo: int,
    search_hi: int,
    center_bright: float,
    is_left: bool,
) -> np.ndarray | None:
    """Trace a vertical or slanted full-height book spine valley across 5 vertical bands."""
    h, w = gray.shape[:2]
    if search_hi - search_lo < 10:
        return None

    ys: list[float] = []
    xs: list[float] = []
    k = max(5, ((search_hi - search_lo) // 16) | 1)
    inner_gap = max(10, w // 25)

    for frac in (0.10, 0.30, 0.50, 0.70, 0.90):
        r0 = max(0, int((frac - 0.08) * h))
        r1 = min(h, int((frac + 0.08) * h))
        band = gray[r0:r1, :]
        prof = np.median(band[:, search_lo:search_hi], axis=0).astype(np.float32)
        prof_smooth = cv2.GaussianBlur(prof.reshape(1, -1), (k, 1), 0).ravel()
        rel_idx = int(np.argmin(prof_smooth))
        col_idx = search_lo + rel_idx
        val = float(prof_smooth[rel_idx])

        if is_left:
            inward_slice = band[:, min(w - 1, col_idx + inner_gap) : int(0.60 * w)]
            outer_slice = band[:, 0 : max(1, col_idx - 2)]
        else:
            inward_slice = band[:, int(0.40 * w) : max(int(0.40 * w) + 1, col_idx - inner_gap)]
            outer_slice = band[:, min(w - 1, col_idx + 2) : w]

        if inward_slice.size == 0 or outer_slice.size == 0:
            continue
        inward_ref = float(np.percentile(inward_slice, 60))
        outer_ref = float(np.percentile(outer_slice, 75))
        # A genuine book spine has a broad shadow valley (>=15px wide), unlike a 1-3px printed exam box border line
        win_lo = max(0, col_idx - 8)
        win_hi = min(w, col_idx + 9)
        valley_broad_med = float(np.median(band[:, win_lo:win_hi]))

        if (
            val < center_bright - 28.0
            and valley_broad_med < center_bright - 16.0
            and inward_ref > val + 20.0
            and outer_ref > val + 12.0
        ):
            ys.append(0.5 * (r0 + r1))
            xs.append(float(col_idx))

    if len(ys) < 4:
        return None

    # Require crease detection in top, middle, and bottom thirds
    has_top = any(y < 0.35 * h for y in ys)
    has_mid = any(0.35 * h <= y <= 0.65 * h for y in ys)
    has_bot = any(y > 0.65 * h for y in ys)
    if not (has_top and has_mid and has_bot):
        return None

    y_arr = np.array(ys, dtype=np.float64)
    x_arr = np.array(xs, dtype=np.float64)
    slope, intercept = np.polyfit(y_arr, x_arr, 1)
    if abs(slope) > 0.16:
        return None
    pred = slope * y_arr + intercept
    if float(np.max(np.abs(pred - x_arr))) > max(12.0, 0.04 * w):
        return None

    y_all = np.arange(h, dtype=np.float64)
    return np.clip(slope * y_all + intercept, 0.0, float(w - 1))


def isolate_single_page(img_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Isolate the dominant single book page (1 -> 1), trimming dark desk borders and diagonal/vertical spine gutters."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    mid_rows = gray[int(0.15 * h) : int(0.85 * h), :]
    col_med = np.median(mid_rows, axis=0).astype(np.float32)
    k = max(5, (w // 120) | 1)
    col_smooth = cv2.GaussianBlur(col_med.reshape(1, -1), (k, 1), 0).ravel()

    center_bright = float(np.percentile(col_smooth[int(0.25 * w) : int(0.75 * w)], 75))
    desk_thresh = min(85.0, center_bright - 95.0)

    # Step 1: Trim genuinely dark outer desk borders on all 4 sides
    x0, x1 = 0, w
    left_desk_limit = int(0.25 * w)
    while x0 < left_desk_limit and col_smooth[x0] < desk_thresh:
        x0 += 1
    right_desk_limit = int(0.75 * w)
    while x1 > right_desk_limit and col_smooth[x1 - 1] < desk_thresh:
        x1 -= 1

    working = img_bgr.copy()
    paper_bgr = np.median(
        img_bgr[int(0.20 * h) : int(0.80 * h), int(0.30 * w) : int(0.75 * w)].reshape(-1, 3),
        axis=0,
    ).astype(np.uint8)

    # Step 2: Detect full-height vertical or slanted adjacent-page spine crease on left or right edge
    if x0 < int(0.05 * w):
        spine_left = _trace_spine_crease(
            gray,
            max(x0 + 2, int(0.02 * w)),
            int(0.28 * w),
            center_bright,
            is_left=True,
        )
        if spine_left is not None:
            if float(spine_left.max() - spine_left.min()) > 4.0:
                for row_y in range(h):
                    cut = round(float(spine_left[row_y]))
                    if cut > 0:
                        working[row_y, :cut] = paper_bgr
                x0 = max(x0, int(np.floor(spine_left.min())) - 2)
            else:
                x0 = max(x0, round(float(np.mean(spine_left))))

    if x1 > int(0.95 * w):
        spine_right = _trace_spine_crease(
            gray,
            int(0.72 * w),
            min(x1 - 2, int(0.98 * w)),
            center_bright,
            is_left=False,
        )
        if spine_right is not None:
            if float(spine_right.max() - spine_right.min()) > 4.0:
                for row_y in range(h):
                    cut = round(float(spine_right[row_y]))
                    if cut < w:
                        working[row_y, cut:] = paper_bgr
                x1 = min(x1, int(np.ceil(spine_right.max())) + 2)
            else:
                x1 = min(x1, round(float(np.mean(spine_right))))

    # Top/bottom genuinely dark desk borders (never soft ambient paper shadow)
    y0, y1 = 0, h
    mid_cols = gray[:, max(x0, int(0.15 * w)) : min(x1, int(0.85 * w))]
    row_med = np.median(mid_cols, axis=1).astype(np.float32)
    top_limit = int(0.12 * h)
    while y0 < top_limit and row_med[y0] < desk_thresh:
        y0 += 1
    bot_limit = int(0.88 * h)
    while y1 > bot_limit and row_med[y1 - 1] < desk_thresh:
        y1 -= 1

    if (x1 - x0) < int(0.5 * w) or (y1 - y0) < int(0.5 * h):
        return img_bgr.copy(), (0, 0, w, h)

    return working[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def suppress_color_ink_and_bleedthrough(
    img_bgr: np.ndarray,
    deshadow_hook: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strip colored pen/highlighter marks relative to paper white-balance, normalize lighting, and lift bleed-through."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Estimate paper base chromaticity from upper-luminance pixels (robust to warm desk lamps / yellowed paper)
    bright_mask = L_ch >= float(np.percentile(L_ch, 60))
    a_paper = float(np.median(a_ch[bright_mask])) if bright_mask.any() else 128.0
    b_paper = float(np.median(b_ch[bright_mask])) if bright_mask.any() else 128.0

    # Distance from paper chromaticity; protect dark neutral black/gray printed ink (near a=128, b=128)
    delta_paper = np.hypot(a_ch - a_paper, b_ch - b_paper)
    neutral_chroma = np.hypot(a_ch - 128.0, b_ch - 128.0)
    is_dark_neutral_print = (L_ch < 135.0) & (neutral_chroma < 18.0)

    raw_color_mask = ((delta_paper > 28.0) & (~is_dark_neutral_print)).astype(np.uint8) * 255
    # Safety cap: ambient lighting cast must never wipe a whole page
    if float((raw_color_mask > 0).mean()) > 0.35:
        raw_color_mask[:] = 0

    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    handwriting_mask = cv2.dilate(raw_color_mask, kernel3, iterations=1)

    working = img_bgr.copy()
    if int(handwriting_mask.max()) > 0:
        working = cv2.inpaint(working, handwriting_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    if deshadow_hook is not None:
        working = deshadow_hook(working)

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # Slowly-varying paper illumination estimation via morphological closing + Gaussian blur
    # Downsample 4x on high-res scans (>=600px) for ~10-15x faster CPU background estimation
    if min(h, w) >= 600:
        hs, ws = max(32, h // 4), max(32, w // 4)
        gray_small = cv2.resize(gray, (ws, hs), interpolation=cv2.INTER_AREA)
        bg_k = min(31, max(9, (min(hs, ws) // 25) | 1))
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        bg_small = cv2.morphologyEx(gray_small, cv2.MORPH_CLOSE, morph_kernel)
        bg_small = cv2.GaussianBlur(bg_small, (bg_k, bg_k), 0).astype(np.float32)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg_k = min(81, max(15, (min(h, w) // 25) | 1))
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, morph_kernel)
        bg = cv2.GaussianBlur(bg, (bg_k, bg_k), 0).astype(np.float32)

    norm = np.clip((gray.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0.0, 255.0)

    # Pixelwise bleed-through tone curve: keeps faint thin math strokes (exponents/subscripts)
    # crisp and dark via convex gamma while lifting faint bleed-through (>= 222) cleanly to 255.
    low_cut = 122.0
    high_cut = 222.0
    t = np.clip((norm - low_cut) / (high_cut - low_cut), 0.0, 1.0)
    out = 255.0 * (t**1.95)
    dark = norm < low_cut
    out[dark] = (norm[dark] / low_cut) * 16.0

    clean_gray = np.clip(out, 0, 255).astype(np.uint8)
    clean_bgr = cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2BGR)
    return clean_bgr, handwriting_mask


def _trim_dark_frame(img_bgr: np.ndarray) -> np.ndarray:
    """Trim any thin synthetic dark padding frame (<6% per side) left around a bright rectified page."""
    h, w = img_bgr.shape[:2]
    if h < 100 or w < 100:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    center_med = float(np.median(gray[int(0.2 * h) : int(0.8 * h), int(0.2 * w) : int(0.8 * w)]))
    if center_med < 130.0:
        return img_bgr
    thresh = 55.0
    x0, x1, y0, y1 = 0, w, 0, h
    max_x = int(0.06 * w)
    max_y = int(0.06 * h)
    while x0 < max_x and float(np.median(gray[:, x0])) < thresh:
        x0 += 1
    while x1 > w - max_x and float(np.median(gray[:, x1 - 1])) < thresh:
        x1 -= 1
    while y0 < max_y and float(np.median(gray[y0, :])) < thresh:
        y0 += 1
    while y1 > h - max_y and float(np.median(gray[y1 - 1, :])) < thresh:
        y1 -= 1
    return img_bgr[y0:y1, x0:x1].copy()


class UVDocDewarper:
    """Reusable context manager that loads UVDoc weights once for a batch of pages and frees VRAM on exit."""

    def __init__(
        self,
        device: str = "cuda",
        cache_dir: Path | None = None,
        model_id: str = "PaddlePaddle/UVDoc_safetensors",
        local_files_only: bool = False,
    ) -> None:
        self.device = device
        self.cache_dir = cache_dir
        self.model_id = model_id
        self.local_files_only = local_files_only
        self._use_device = "cpu"
        self._processor: object | None = None
        self._model: object | None = None

    def __enter__(self) -> Self:
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        import torch
        import transformers

        self._use_device = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        load_kwargs = {
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            "local_files_only": self.local_files_only,
        }
        self._processor = transformers.AutoImageProcessor.from_pretrained(self.model_id, **load_kwargs)
        model = transformers.AutoModel.from_pretrained(self.model_id, **load_kwargs)
        model = model.to(self._use_device)
        model.eval()
        self._model = model
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def dewarp(self, img_bgr: np.ndarray) -> np.ndarray:
        """Geometrically unwarp a single curved book photo using the loaded UVDoc model."""
        if self._model is None or self._processor is None:
            raise RuntimeError("UVDocDewarper must be used inside a 'with' block before calling dewarp().")
        import torch

        # Add 2% paper-colored buffer (protecting edge headers/page numbers) + 5% dark neutral
        # frame matching UVDoc's training domain so the predicted mesh covers 100% of the page.
        h0, w0 = img_bgr.shape[:2]
        paper_bgr = tuple(
            int(v)
            for v in np.median(
                img_bgr[int(0.2 * h0) : max(1, int(0.8 * h0)), int(0.2 * w0) : max(1, int(0.8 * w0))].reshape(-1, 3),
                axis=0,
            )
        )
        pad_paper = max(12, int(0.02 * min(h0, w0)))
        pad_dark = max(24, int(0.05 * min(h0, w0)))
        buffered = cv2.copyMakeBorder(
            img_bgr, pad_paper, pad_paper, pad_paper, pad_paper, cv2.BORDER_CONSTANT, value=paper_bgr
        )
        padded = cv2.copyMakeBorder(
            buffered, pad_dark, pad_dark, pad_dark, pad_dark, cv2.BORDER_CONSTANT, value=(25, 25, 25)
        )

        pil_rgb = Image.fromarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))
        processor: object = self._processor
        inputs = processor(images=pil_rgb, return_tensors="pt")  # type: ignore[operator]
        orig_images = inputs.pop("original_images", None)
        tensor_inputs = {k: v.to(self._use_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**tensor_inputs)  # type: ignore[operator]

        if hasattr(processor, "post_process_document_rectification") and orig_images is not None:
            rectified = processor.post_process_document_rectification(outputs.last_hidden_state, orig_images)
            if rectified:
                rect_item = rectified[0]
                if isinstance(rect_item, dict):
                    rect_item = rect_item.get("images")
                if isinstance(rect_item, Image.Image):
                    out_bgr = cv2.cvtColor(np.array(rect_item), cv2.COLOR_RGB2BGR)
                    return _trim_dark_frame(out_bgr)
                if isinstance(rect_item, torch.Tensor):
                    arr = rect_item.detach().cpu().numpy()
                elif rect_item is not None:
                    arr = np.asarray(rect_item)
                else:
                    arr = None
                if arr is not None and arr.ndim == 3:
                    if arr.shape[0] == 3 and arr.shape[2] != 3:
                        arr = np.transpose(arr, (1, 2, 0))
                    if arr.shape[2] == 3:
                        if arr.dtype != np.uint8:
                            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                        return _trim_dark_frame(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        return img_bgr.copy()


def dewarp_uvdoc(
    img_bgr: np.ndarray,
    device: str = "cuda",
    cache_dir: Path | None = None,
    model_id: str = "PaddlePaddle/UVDoc_safetensors",
    local_files_only: bool = False,
) -> np.ndarray:
    """Geometrically unwarp a curved book photo using UVDoc PyTorch weights and release VRAM."""
    with UVDocDewarper(
        device=device,
        cache_dir=cache_dir,
        model_id=model_id,
        local_files_only=local_files_only,
    ) as dewarper:
        return dewarper.dewarp(img_bgr)


def run_stage1(
    image_path: Path,
    workdir: Path,
    config: FullCRConfig,
    use_neural_dewarp: bool = True,
    deshadow_hook: Callable[[np.ndarray], np.ndarray] | None = None,
    dewarper: UVDocDewarper | None = None,
) -> RestoreOutputs:
    """Execute Stage 1 restoration producing full-color dewarped_orig + clean monochrome page + handwriting mask."""
    workdir.mkdir(parents=True, exist_ok=True)
    raw = imread_unicode(image_path)
    cropped, crop_box = isolate_single_page(raw)

    if use_neural_dewarp:
        try:
            if dewarper is not None:
                dewarped = dewarper.dewarp(cropped)
            else:
                dewarped = dewarp_uvdoc(
                    cropped,
                    device=config.device,
                    cache_dir=config.model_cache_dir,
                    model_id=config.uvdoc_model_id,
                    local_files_only=config.offline,
                )
        except Exception as exc:  # noqa: BLE001 - graceful fallback when optional UVDoc weights unavailable
            logger.warning("UVDoc neural dewarp skipped/failed (%s); continuing with cropped page.", exc)
            dewarped = cropped
    else:
        dewarped = cropped

    clean_page, handwriting_mask = suppress_color_ink_and_bleedthrough(
        dewarped,
        deshadow_hook=deshadow_hook,
    )

    dewarped_path = workdir / "dewarped_orig.png"
    clean_path = workdir / "clean_page.png"
    mask_path = workdir / "handwriting_mask.png"

    imwrite_unicode(dewarped_path, dewarped)
    imwrite_unicode(clean_path, clean_page)
    imwrite_unicode(mask_path, handwriting_mask)

    h, w = dewarped.shape[:2]
    return RestoreOutputs(
        dewarped_orig_path=dewarped_path,
        clean_page_path=clean_path,
        handwriting_mask_path=mask_path,
        width_px=w,
        height_px=h,
        crop_box_px=crop_box,
    )
