from pathlib import Path

import cv2
import numpy as np

from fullcr.config import FullCRConfig
from fullcr.stages.s1_restore import (
    isolate_single_page,
    run_stage1,
    suppress_color_ink_and_bleedthrough,
)


def _make_book_photo_with_left_gutter() -> np.ndarray:
    """Synthesize a 1000x1400 open-book photo: left neighbor (0-120px), dark spine gutter (120-160px), main page (160-990px)."""
    img = np.full((1400, 1000, 3), 235, dtype=np.uint8)
    # Left neighbor page text (x=20..100)
    for y in range(200, 1100, 120):
        cv2.putText(img, "LEFT", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 40), 2)
    # Dark vertical spine gutter around x=120..160
    for x in range(115, 165):
        dist = abs(x - 140)
        val = int(55 + (dist / 25.0) * 140)
        img[:, x] = (val, val, val)
    # Main target page text starting at x=190 (close to spine)
    for y in range(200, 1100, 120):
        cv2.putText(img, "MAIN TEXT 17.5", (190, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (25, 25, 25), 2)
    return img


def test_isolate_single_page_cuts_left_gutter_without_clipping_target_text() -> None:
    img = _make_book_photo_with_left_gutter()
    cropped, (x0, _y0, x1, _y1) = isolate_single_page(img)

    # Gutter valley around x=140 must be cropped off, without slicing into x=190 main text
    assert 120 <= x0 <= 175
    assert x1 >= 950
    assert cropped.shape[1] == (x1 - x0)
    # Ensure main text ink remains inside cropped page (leftmost main text near x=190-x0)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    local_text_x = 190 - x0
    assert gray[160:220, local_text_x : local_text_x + 80].min() < 80


def test_isolate_single_page_preserves_gutter_free_loose_sheet() -> None:
    img = np.full((1200, 900, 3), 245, dtype=np.uint8)
    cv2.putText(img, "HEADER", (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(img, "BODY LINE", (80, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    cropped, (x0, y0, x1, y1) = isolate_single_page(img)
    area_ratio = ((x1 - x0) * (y1 - y0)) / (img.shape[0] * img.shape[1])
    assert area_ratio >= 0.95
    assert cropped.shape[0] >= 1140 and cropped.shape[1] >= 855


def test_suppress_color_ink_and_bleedthrough_preserves_phasor_dots() -> None:
    # Paper background slightly uneven gray (220..240)
    img = np.full((400, 500, 3), 232, dtype=np.uint8)
    # Faint gray bleed-through text (intensity ~202)
    cv2.putText(img, "BACKSIDE", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (202, 202, 202), 3)
    # Printed black uppercase U and tiny 3x3 black phasor dot directly above it
    cv2.putText(img, "U", (200, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
    img[135:138, 212:215] = (15, 15, 15)  # 3x3 phasor dot
    # Saturated blue pen mark and bright yellow highlighter strip (BGR)
    cv2.line(img, (60, 300), (240, 300), (210, 60, 20), 4)
    img[260:280, 280:420] = (40, 245, 245)

    clean, mask = suppress_color_ink_and_bleedthrough(img)
    gray_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    # 3x3 phasor dot must survive crisp and dark
    assert int(gray_clean[134:139, 211:216].min()) < 80
    # Bleed-through region lifted clean near pure white
    assert float(gray_clean[190:230, 50:180].mean()) > 240.0
    # Blue pen & yellow highlighter stripped from clean_page and recorded in handwriting_mask
    assert float(gray_clean[296:304, 60:240].mean()) > 235.0
    assert float(gray_clean[262:278, 285:415].mean()) > 235.0
    assert int(mask[296:304, 60:240].max()) > 0
    assert int(mask[262:278, 285:415].max()) > 0


def test_run_stage1_writes_dual_views_and_preserves_color_in_dewarped_orig(tmp_path: Path) -> None:
    img = np.full((600, 450, 3), 235, dtype=np.uint8)
    # Colored region simulating an L2 photo block (red square in BGR)
    img[300:400, 220:320] = (30, 40, 220)
    cv2.putText(img, "TEST", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)

    src_path = tmp_path / "sample.png"
    cv2.imwrite(str(src_path), img)
    cfg = FullCRConfig.from_env(offline=True)

    out = run_stage1(src_path, tmp_path / "work", cfg, use_neural_dewarp=False)
    assert out.dewarped_orig_path.exists()
    assert out.clean_page_path.exists()
    assert out.handwriting_mask_path.exists()

    orig_im = cv2.imread(str(out.dewarped_orig_path))
    clean_im = cv2.imread(str(out.clean_page_path))
    mask_im = cv2.imread(str(out.handwriting_mask_path), cv2.IMREAD_GRAYSCALE)
    assert orig_im.shape[:2] == clean_im.shape[:2] == mask_im.shape[:2]
    assert (out.width_px, out.height_px) == (orig_im.shape[1], orig_im.shape[0])
    # Full color preserved in dewarped_orig.png (red channel >> blue channel in photo block)
    patch = orig_im[310:390, 230:310]
    assert float(patch[:, :, 2].mean()) - float(patch[:, :, 0].mean()) > 120.0


def test_isolate_single_page_on_real_page_233_keeps_curved_left_text_and_bottom_page_number(
    sample_page233_path: Path,
) -> None:
    """Regression test: must cut left neighbor page without slicing curved left text or shaded bottom page number 233."""
    from fullcr.stages.s1_restore import imread_unicode

    raw = imread_unicode(sample_page233_path)
    h, _w = raw.shape[:2]
    cropped, (x0, y0, x1, y1) = isolate_single_page(raw)

    # Diagonal spine crease on page_233.jpg runs from x~95 (top) to x~52 (bottom);
    # cutting at min spine x preserves bottom-left text while masking top-left neighbor wedge.
    assert 45 <= x0 <= 90, f"Expected x0 near bottom spine crease [45, 90], got {x0}"
    # Bottom ambient shading is paper (not desk): must preserve bottom line & page number 233
    assert y1 >= h - 15, f"Bottom cropped too aggressively: y1={y1} vs h={h}"
    assert y0 <= 15, f"Top cropped too aggressively: y0={y0}"
    assert cropped.shape[0] == (y1 - y0) and cropped.shape[1] == (x1 - x0)


def test_suppress_color_ink_preserves_warm_desk_lamp_yellowed_book_page() -> None:
    """Critical #3: warm-lit yellowed paper (high absolute HSV sat) must NOT be wiped blank."""
    # Warm yellowed paper BGR (170, 215, 240) -> HSV saturation ~74 > 45
    img = np.full((400, 500, 3), (170, 215, 240), dtype=np.uint8)
    cv2.putText(img, "CIRCUIT 17.5", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (28, 28, 32), 2)
    # Add actual bright blue pen stroke (BGR)
    cv2.line(img, (60, 300), (260, 300), (220, 60, 25), 4)

    clean, mask = suppress_color_ink_and_bleedthrough(img)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    # Printed black text MUST survive crisp and dark (not wiped to 255!)
    assert int(gray[160:220, 60:320].min()) < 80
    # Paper fraction flagged in handwriting_mask must stay tiny (only the blue pen line)
    assert float((mask > 0).mean()) < 0.08
    # Blue pen stroke itself should still be detected & suppressed
    assert int(mask[296:304, 60:260].max()) > 0
    assert float(gray[296:304, 60:260].mean()) > 225.0


def test_isolate_single_page_trims_dark_left_desk_and_keeps_left_dark_figure() -> None:
    """Important #3: trim uniform dark left desk strip cleanly, but do not slice a loose sheet with a tall dark figure."""
    # Case 1: uniform dark left desk strip (x=0..150, intensity ~35), bright page x=150..999
    desk_img = np.full((1200, 1000, 3), 235, dtype=np.uint8)
    desk_img[:, :150] = (35, 35, 35)
    cv2.putText(desk_img, "PAGE TEXT", (200, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
    _, (dx0, _, dx1, _) = isolate_single_page(desk_img)
    assert 135 <= dx0 <= 165, f"Dark left desk not cleanly trimmed: x0={dx0}"
    assert dx1 >= 980

    # Case 2: gutter-free loose sheet with a tall dark figure/sidebar at x=80..220, y=250..900
    fig_img = np.full((1200, 1000, 3), 240, dtype=np.uint8)
    fig_img[250:900, 80:220] = (45, 45, 45)
    _, (fx0, _, _fx1, _) = isolate_single_page(fig_img)
    assert fx0 <= 20, f"Loose sheet dark figure falsely sliced off at x0={fx0}"


def test_dewarp_uvdoc_unwraps_dict_tensor_and_respects_offline_local_files_only(monkeypatch, tmp_path: Path) -> None:
    """Critical #2: dewarp_uvdoc must unwrap transformers dict['images'] CUDA/CPU tensor and pass local_files_only=offline."""
    import torch

    from fullcr.stages import s1_restore

    recorded_kwargs: list[dict] = []

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded_kwargs.append(kwargs)
            return cls()

        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 16, 16)), "original_images": [images]}

        def post_process_document_rectification(self, hidden, orig_images):
            # Matches real transformers 5.27.1 UVDocImageProcessor return type: list[dict[str, Tensor(H,W,3) RGB uint8]]
            t = torch.full((40, 30, 3), 0, dtype=torch.uint8)
            t[:, :, 0] = 200  # R=200, G=10, B=20 -> in BGR should become B=20, G=10, R=200
            t[:, :, 1] = 10
            t[:, :, 2] = 20
            return [{"images": t}]

    class FakeOut:
        last_hidden_state = torch.zeros((1, 2, 16, 16))

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            recorded_kwargs.append(kwargs)
            return cls()

        def to(self, dev):
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            return FakeOut()

    from transformers import AutoImageProcessor, AutoModel

    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", classmethod(lambda cls, m, **kw: FakeProcessor.from_pretrained(m, **kw)))
    monkeypatch.setattr(AutoModel, "from_pretrained", classmethod(lambda cls, m, **kw: FakeModel.from_pretrained(m, **kw)))

    src = np.full((50, 60, 3), 120, dtype=np.uint8)
    out = s1_restore.dewarp_uvdoc(src, device="cpu", cache_dir=tmp_path, local_files_only=True)
    assert out.shape == (40, 30, 3)
    # RGB (200, 10, 20) converted to BGR (20, 10, 200)
    assert tuple(int(x) for x in out[0, 0]) == (20, 10, 200)
    assert all(kw.get("local_files_only") is True for kw in recorded_kwargs)


def test_isolate_single_page_traces_diagonal_spine_preserving_bottom_left_text() -> None:
    """Slanted book spine (x=115 top -> x=60 bottom) must erase top-left neighbor text while keeping bottom-left main text."""
    h, w = 1000, 760
    img = np.full((h, w, 3), 232, dtype=np.uint8)
    # Draw diagonal dark spine crease from x=115 (y=0) to x=60 (y=999)
    for y in range(h):
        cx = round(115 - 55 * (y / (h - 1)))
        for dx in range(-18, 19):
            xx = cx + dx
            if 0 <= xx < w:
                val = int(75 + (abs(dx) / 18.0) * 140)
                img[y, xx] = (val, val, val)
    # Neighbor page text in top-left (x=25..80, y=150) -> MUST be erased/cropped
    cv2.putText(img, "NEIGH", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    # Bottom-left main page text at x=82..200, y=880 (right of bottom spine x=66, left of top spine x=115!) -> MUST survive!
    cv2.putText(img, "MAIN", (82, 880), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2)

    cropped, (x0, _y0, _x1, _y1) = isolate_single_page(img)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    # Must not slice vertically past bottom-left main text at x=82
    assert x0 <= 74, f"Vertical cut sliced off diagonal bottom-left text: x0={x0}"
    local_main_x = 82 - x0
    assert int(gray[850:890, local_main_x : local_main_x + 70].min()) < 80
    # Top-left neighbor text (originally x=20..80, y=120..160) must be masked out if inside cropped frame
    if 80 > x0:
        assert int(gray[120:160, 0 : max(1, 80 - x0)].min()) > 170


def test_suppress_color_ink_keeps_faint_math_strokes_dark_and_high_contrast() -> None:
    """Thin faded math exponents/subscripts (~165 on 232 paper) must stay crisp/dark (<105) while bleed-through (~204) lifts to white."""
    img = np.full((300, 400, 3), 232, dtype=np.uint8)
    # Faint math stroke (e.g. thin gamma exponent)
    cv2.line(img, (80, 100), (160, 100), (162, 162, 162), 2)
    # Faint backside bleed-through
    cv2.line(img, (80, 200), (220, 200), (204, 204, 204), 3)

    clean, _ = suppress_color_ink_and_bleedthrough(img)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    assert int(gray[98:103, 90:150].min()) < 105, f"Faint math stroke washed out: min={gray[98:103, 90:150].min()}"
    assert float(gray[197:203, 90:210].mean()) > 245.0


def test_isolate_single_page_does_not_mistake_thin_printed_exam_border_frame_for_book_spine() -> None:
    """Printed exam paper with 2px black rectangular frame at x=12%..88% on white page must keep full page margins."""
    h, w = 1400, 1000
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Draw crisp 2px black exam border rectangle inside white A4 margins
    cv2.rectangle(img, (120, 100), (880, 1280), (15, 15, 15), 2)
    cv2.putText(img, "EXAM TITLE", (320, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)

    cropped, (x0, _y0, x1, _y1) = isolate_single_page(img)
    assert x0 <= 20, f"Thin left exam border falsely cropped as spine: x0={x0}"
    assert x1 >= w - 20, f"Thin right exam border falsely cropped as spine: x1={x1}"
    assert cropped.shape[1] >= int(0.95 * w)


def test_uvdoc_dewarper_context_loads_model_once_across_multiple_pages(monkeypatch, tmp_path: Path) -> None:
    """UVDocDewarper context manager must load model weights once for a batch of pages and reuse them."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    from fullcr.stages.s1_restore import UVDocDewarper

    load_counts = {"proc": 0, "model": 0}

    class FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 16, 16)), "original_images": [images]}

        def post_process_document_rectification(self, hidden, orig_images):
            return [{"images": torch.full((40, 30, 3), 220, dtype=torch.uint8)}]

    class FakeOut:
        last_hidden_state = torch.zeros((1, 2, 16, 16))

    class FakeModel:
        def to(self, dev):
            return self

        def eval(self):
            return self

        def __call__(self, **kwargs):
            return FakeOut()

    def _load_proc(cls, m, **kw):
        load_counts["proc"] += 1
        return FakeProcessor()

    def _load_model(cls, m, **kw):
        load_counts["model"] += 1
        return FakeModel()

    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", classmethod(_load_proc))
    monkeypatch.setattr(AutoModel, "from_pretrained", classmethod(_load_model))

    img = np.full((60, 50, 3), 200, dtype=np.uint8)
    with UVDocDewarper(device="cpu", cache_dir=tmp_path, local_files_only=True) as dewarper:
        r1 = dewarper.dewarp(img)
        r2 = dewarper.dewarp(img)
        r3 = dewarper.dewarp(img)
    assert r1.shape == r2.shape == r3.shape == (40, 30, 3)
    assert load_counts == {"proc": 1, "model": 1}





