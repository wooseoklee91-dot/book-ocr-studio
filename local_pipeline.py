"""
Local High-Speed Parallel Book OCR Pipeline
Optimized for Windows 11 + Intel Core Ultra 5 125H (14 cores / 18 threads, 32GB RAM)

Pipeline:
  1. Parallel Spread Splitter (ProcessPoolExecutor + 40 DPI gutter + inner-margin blank drop)
  2. Multi-Process RapidOCR Korean (PP-OCRv5 Mobile, Intel OpenVINO -> ONNX fallback)
     with anti-thrashing thread pinning & atomic chunk checkpoints (resume supported)
  3. 2-Stage Heading Hierarchy (visual bbox font-height clustering + rules -> optional 1-call Gemini review)
  4. kiwipiepy Korean line-wrap & spacing repair
  5. Crisp 3-file output:
     - <book>_structured.pdf  (nested bookmarks only; Samsung Notes / GoodNotes / Drive auto-OCR ready)
     - <book>.epub            (SVG cover, nested TOC, dark/sepia/E-ink responsive CSS)
     - <book>.md              (clean structured Markdown for AI / Notion / Obsidian)
"""

import argparse
import ctypes
import gc
import html
import io
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image, ImageOps
from tqdm import tqdm

# Reconfigure stdout/stderr to UTF-8 on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# .env helper (zero external dependency)
# ---------------------------------------------------------------------------
def load_dotenv(env_path: str) -> None:
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Stage 1: Parallel Spread Splitter
# ---------------------------------------------------------------------------
def _find_gutter_x(gray: np.ndarray, min_ratio: float = 0.44, max_ratio: float = 0.56) -> int:
    h, w = gray.shape
    x_start = int(w * min_ratio)
    x_end = int(w * max_ratio)
    band = gray[:, x_start:x_end].astype(np.float32)
    bg = float(np.median(band))
    ink_score = np.abs(band - bg).mean(axis=0)
    grad_score = np.abs(np.diff(band, axis=0)).mean(axis=0)
    center_offset = np.abs(np.arange(x_start, x_end) - (w / 2.0)) / max(1.0, w)
    total_score = ink_score + grad_score * 0.8 + center_offset * 4.0
    return x_start + int(np.argmin(total_score))


def _is_blank_page(gray: np.ndarray, ink_delta: float = 18.0, min_ink_ratio: float = 0.006) -> bool:
    """Ignore viewer chrome margins (top 8%, bottom 11%, left/right 4%) so progress bars don't fool detection."""
    h, w = gray.shape
    y0, y1 = int(h * 0.08), max(int(h * 0.08) + 1, int(h * 0.89))
    x0, x1 = int(w * 0.04), max(int(w * 0.04) + 1, int(w * 0.96))
    inner = gray[y0:y1, x0:x1]
    bg = float(np.median(inner))
    ink_ratio = float((np.abs(inner.astype(np.float32) - bg) > ink_delta).mean())
    return ink_ratio < min_ink_ratio


def _deskew_rgb_gentle(rgb: np.ndarray) -> np.ndarray:
    """Straighten slightly tilted book pages (0.35°..7.0°) to crisp 0.0° with white border fill."""
    import cv2

    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ds_w, ds_h = max(32, w // 8), max(32, h // 8)
    g_small = cv2.resize(gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(
        cv2.morphologyEx(g_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
        (0, 0),
        sigmaX=7.0,
    )
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    norm_g = np.clip((gray.astype(np.float32) / np.maximum(bg_full.astype(np.float32), 20.0)) * 245.0, 0, 255).astype(np.uint8)
    _, bin_inv = cv2.threshold(norm_g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    angle = _estimate_skew_angle(bin_inv)
    if 0.35 <= abs(angle) <= 7.0:
        rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        return cv2.warpAffine(
            rgb,
            rot,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return rgb


def _normalize_page_canvas(
    rgb: np.ndarray,
    target_w: int,
    target_h: int,
    is_cover: bool = False,
) -> np.ndarray:
    """
    Center the page's text/content block on a uniform white (target_w x target_h) canvas
    with clean consistent margins (ignoring tiny edge dust / tablet bezels).
    Preserves full-bleed color covers without cropping.
    """
    import cv2

    h, w = rgb.shape[:2]
    if h < 40 or w < 40:
        return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Full-bleed cover check: preserve artwork cleanly inside uniform target canvas
    if is_cover:
        edge_t = rgb[: max(2, h // 40), :, :]
        edge_b = rgb[h - max(2, h // 40) :, :, :]
        edge_l = rgb[:, : max(2, w // 40), :]
        edge_r = rgb[:, w - max(2, w // 40) :, :]
        border_mean = float(np.mean([edge_t.mean(), edge_b.mean(), edge_l.mean(), edge_r.mean()]))
        if border_mean < 228.0:
            canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
            scale = min(target_w / float(w), target_h / float(h))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
            ox, oy = (target_w - nw) // 2, (target_h - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = resized
            return canvas

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1) Trim thin dark scanner / bezel edges (up to 3.5% inward)
    max_trim_x = int(w * 0.035)
    max_trim_y = int(h * 0.035)
    tx0, tx1, ty0, ty1 = 0, w, 0, h
    while tx0 < max_trim_x and float(gray[:, tx0].mean()) < 185.0:
        tx0 += 1
    while tx1 > w - max_trim_x and float(gray[:, tx1 - 1].mean()) < 185.0:
        tx1 -= 1
    while ty0 < max_trim_y and float(gray[ty0, :].mean()) < 185.0:
        ty0 += 1
    while ty1 > h - max_trim_y and float(gray[ty1 - 1, :].mean()) < 185.0:
        ty1 -= 1

    work_rgb = rgb[ty0:ty1, tx0:tx1]
    work_gray = gray[ty0:ty1, tx0:tx1]
    wh, ww = work_gray.shape
    if wh < 40 or ww < 40:
        work_rgb, work_gray = rgb, gray
        wh, ww = h, w

    # 2) Illumination-normalized ink mask (ignores soft shadows & corner dust)
    ds_w, ds_h = max(24, ww // 8), max(24, wh // 8)
    g_small = cv2.resize(work_gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(
        cv2.morphologyEx(g_small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))),
        (0, 0),
        sigmaX=6.0,
    )
    bg_full = cv2.resize(bg_small, (ww, wh), interpolation=cv2.INTER_LINEAR)
    norm_g = np.clip((work_gray.astype(np.float32) / np.maximum(bg_full.astype(np.float32), 20.0)) * 248.0, 0, 255).astype(np.uint8)
    ink = (norm_g < 212).astype(np.uint8)

    # Suppress outer 1.5% edge noise and tiny specks
    pad_e_x = max(2, int(ww * 0.015))
    pad_e_y = max(2, int(wh * 0.015))
    ink[:pad_e_y, :] = 0
    ink[-pad_e_y:, :] = 0
    ink[:, :pad_e_x] = 0
    ink[:, -pad_e_x:] = 0

    # Erase small isolated viewer icons / mouse cursors (↖, ⇔, bookmark icon) in outer margins
    raw_ink_mask = (norm_g < 220).astype(np.uint8)
    raw_ink_mask[:pad_e_y, :] = 0
    raw_ink_mask[-pad_e_y:, :] = 0
    raw_ink_mask[:, :pad_e_x] = 0
    raw_ink_mask[:, -pad_e_x:] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))

    col_cnt = ink.sum(axis=0)
    dense_cols = np.where(col_cnt >= max(16, int(wh * 0.018)))[0]
    if len(dense_cols) >= 20:
        main_x0, main_x1 = int(dense_cols[0]), int(dense_cols[-1])
        n_cc, _, cc_stats, _ = cv2.connectedComponentsWithStats(raw_ink_mask)
        work_rgb_clean = None
        for k in range(1, n_cc):
            cx = int(cc_stats[k, cv2.CC_STAT_LEFT])
            cy = int(cc_stats[k, cv2.CC_STAT_TOP])
            ccw = int(cc_stats[k, cv2.CC_STAT_WIDTH])
            cch = int(cc_stats[k, cv2.CC_STAT_HEIGHT])
            area = int(cc_stats[k, cv2.CC_STAT_AREA])
            if ccw <= 56 and cch <= 56 and area <= 1600:
                if (cx + ccw < main_x0 - 10) or (cx > main_x1 + 10):
                    if work_rgb_clean is None:
                        work_rgb_clean = work_rgb.copy()
                    ex0 = max(0, cx - 3)
                    ey0 = max(0, cy - 3)
                    ex1 = min(ww, cx + ccw + 3)
                    ey1 = min(wh, cy + cch + 3)
                    work_rgb_clean[ey0:ey1, ex0:ex1] = 255
                    ink[ey0:ey1, ex0:ex1] = 0
        if work_rgb_clean is not None:
            work_rgb = work_rgb_clean
            col_cnt = ink.sum(axis=0)

    row_cnt = ink.sum(axis=1)
    r_thresh = max(3, int(ww * 0.002))
    c_thresh = max(3, int(wh * 0.002))
    active_rows = np.where(row_cnt >= r_thresh)[0]
    active_cols = np.where(col_cnt >= c_thresh)[0]

    if len(active_rows) >= 10 and len(active_cols) >= 10:
        # Ignore isolated single-line bottom corner marks by trimming thin 1-3px outliers only
        y0, y1 = int(active_rows[0]), int(active_rows[-1]) + 1
        x0, x1 = int(active_cols[0]), int(active_cols[-1]) + 1
        # Small breathing pad around text block
        x0 = max(0, x0 - 6)
        y0 = max(0, y0 - 6)
        x1 = min(ww, x1 + 6)
        y1 = min(wh, y1 + 6)
        crop = work_rgb[y0:y1, x0:x1]
    else:
        crop = work_rgb

    ch, cw = crop.shape[:2]
    margin_x = int(round(target_w * 0.085))
    margin_y = int(round(target_h * 0.075))
    inner_w = max(32, target_w - 2 * margin_x)
    inner_h = max(32, target_h - 2 * margin_y)

    scale = min(inner_w / float(max(1, cw)), inner_h / float(max(1, ch)))
    # Avoid blowing up sparse divider pages (e.g. PART 2 card) or over-upscaling tiny crops
    is_sparse = (cw < ww * 0.58) and (ch < wh * 0.58)
    scale = min(scale, 1.05 if is_sparse else 1.12)

    nw = max(1, min(target_w, int(round(cw * scale))))
    nh = max(1, min(target_h, int(round(ch * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _encode_compact_page_jpeg(pix: pymupdf.Pixmap, jpeg_quality: int = 78) -> Tuple[int, int, bytes]:
    """
    Encode a rendered RGB pixmap into a compact JPEG.
    Automatically converts monochrome/text-only pages to grayscale (keeping covers/color pages RGB).
    """
    w, h = pix.width, pix.height
    is_mono = False
    if pix.n >= 3:
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, pix.n)
        sub = arr[::4, ::4, :3].astype(np.int16)
        diff = np.maximum(np.abs(sub[:, :, 0] - sub[:, :, 1]), np.abs(sub[:, :, 1] - sub[:, :, 2]))
        if float(np.percentile(diff, 99.0)) < 14.0:
            is_mono = True

    if is_mono:
        g_pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
        jpg_bytes = g_pix.tobytes("jpeg", jpg_quality=jpeg_quality)
        del g_pix
    else:
        jpg_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
    return w, h, jpg_bytes


def _get_page_native_zoom_cap(page: pymupdf.Page, pw: float, ph: float) -> float:
    """
    If a PDF page wraps a single raster image with no native text (e.g. Chrome screenshot PDF where
    1px == 1pt at 72 DPI), return the exact native pixel ratio so we NEVER upscale it.
    """
    try:
        if page.get_text("text").strip():
            return 100.0
        imgs = page.get_images(full=True)
        if len(imgs) == 1:
            img_w, img_h = float(imgs[0][2]), float(imgs[0][3])
            if img_w > 0 and img_h > 0:
                return max(img_w / max(1.0, pw), img_h / max(1.0, ph))
    except Exception:
        pass
    return 100.0


def _encode_rgb_compact_jpeg(rgb: np.ndarray, jpeg_quality: int = 78) -> Tuple[int, int, bytes]:
    """Encode an HxWx3 RGB uint8 numpy array into compact JPEG (auto-grayscale for B&W text pages)."""
    import cv2

    h, w = rgb.shape[:2]
    sub = rgb[::4, ::4, :3].astype(np.int16)
    diff = np.maximum(np.abs(sub[:, :, 0] - sub[:, :, 1]), np.abs(sub[:, :, 1] - sub[:, :, 2]))
    is_mono = float(np.percentile(diff, 99.0)) < 14.0
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    if is_mono:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ok, buf = cv2.imencode(".jpg", gray, params)
    else:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, params)
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    return w, h, buf.tobytes()


def _encode_rgb_compact_page(
    rgb: np.ndarray,
    is_cover: bool = False,
    scan_mode: bool = False,
    jpeg_quality: int = 76,
) -> Tuple[int, int, bytes]:
    """
    Encode an HxWx3 RGB uint8 page image into a crisp, ultra-compact PDF image stream:
      - Covers: preserved RGB JPEG (Q78, gentle unsharp in scan_mode)
      - Color pages: preserved RGB JPEG (Q74, gentle unsharp in scan_mode)
      - B&W photo / shaded-box pages: Grayscale JPEG (Q72, unsharp)
      - Pure text / line-art pages: 2-stage unsharp mask + white-background levels stretch +
        1.5x supersampled 1-bit CCITT Group 4 TIFF (losslessly embedded by PyMuPDF)
    """
    import cv2

    h, w = rgb.shape[:2]

    def _mild_unsharp(img: np.ndarray, alpha: float = 1.35, sigma: float = 1.0) -> np.ndarray:
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
        return cv2.addWeighted(img, alpha, blur, 1.0 - alpha, 0)

    def _enc_rgb_jpg(img_rgb: np.ndarray, q: int) -> Tuple[int, int, bytes]:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
        if not ok:
            raise RuntimeError("JPEG 인코딩 실패")
        return w, h, buf.tobytes()

    if is_cover:
        out_rgb = _mild_unsharp(rgb, alpha=1.25, sigma=1.0) if scan_mode else rgb
        return _enc_rgb_jpg(out_rgb, 78)

    # Preserve dark-background pages (e.g. epigraph cards, dark photos) without white-paper division
    _g_dark = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(_g_dark.mean()) < 120.0 or float((_g_dark < 95).mean()) > 0.25:
        return _enc_rgb_jpg(rgb, 78)

    # Per-channel illumination / white-balance normalization separates warm paper tint from real color ink
    ds_w, ds_h = max(32, w // 8), max(32, h // 8)
    rgb_small = cv2.resize(rgb, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg_small = cv2.GaussianBlur(
        cv2.morphologyEx(rgb_small, cv2.MORPH_CLOSE, close_k),
        (0, 0),
        sigmaX=6.0,
    )
    bg_rgb = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    wb_rgb = np.clip((rgb.astype(np.float32) / np.maximum(bg_rgb.astype(np.float32), 20.0)) * 252.0, 0, 255).astype(np.uint8)

    chroma = wb_rgb.max(axis=2).astype(np.int16) - wb_rgb.min(axis=2).astype(np.int16)
    min_ch = wb_rgb.min(axis=2)
    color_mask = ((chroma > 28) & (min_ch < 220)).astype(np.uint8)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    color_ratio = float(color_mask.mean())

    if color_ratio > 0.0010:
        lab = cv2.cvtColor(wb_rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        if scan_mode:
            b1 = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=0.9)
            u1 = cv2.addWeighted(l_ch, 1.55, b1, -0.55, 0)
            b2 = cv2.GaussianBlur(u1, (0, 0), sigmaX=1.8)
            l_sharp = cv2.addWeighted(u1, 1.25, b2, -0.25, 0)
        else:
            b1 = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=0.8)
            l_sharp = cv2.addWeighted(l_ch, 1.30, b1, -0.30, 0)

        l_clean = np.clip((l_sharp.astype(np.float32) - 38.0) * (255.0 / (228.0 - 38.0)), 0, 255).astype(np.uint8)
        white_bg = l_clean >= 246
        a_ch[white_bg] = 128
        b_ch[white_bg] = 128
        bgr = cv2.cvtColor(cv2.merge([l_clean, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            raise RuntimeError("JPEG 인코딩 실패")
        return w, h, buf.tobytes()

    norm = cv2.cvtColor(wb_rgb, cv2.COLOR_RGB2GRAY)

    mid_mask = ((norm > 75) & (norm < 218)).astype(np.uint8)
    eroded = cv2.erode(mid_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    shaded_ratio = float(eroded.mean())
    if shaded_ratio > 0.015:
        out_g = _mild_unsharp(norm, alpha=1.35, sigma=1.0)
        ok, buf = cv2.imencode(".jpg", out_g, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:
            raise RuntimeError("JPEG 인코딩 실패")
        return w, h, buf.tobytes()

    if scan_mode:
        b1 = cv2.GaussianBlur(norm, (0, 0), sigmaX=0.9)
        u1 = cv2.addWeighted(norm, 1.65, b1, -0.65, 0)
        b2 = cv2.GaussianBlur(u1, (0, 0), sigmaX=1.8)
        sharp = cv2.addWeighted(u1, 1.35, b2, -0.35, 0)
    else:
        b1 = cv2.GaussianBlur(norm, (0, 0), sigmaX=0.8)
        sharp = cv2.addWeighted(norm, 1.35, b1, -0.35, 0)

    stretched = np.clip((sharp.astype(np.float32) - 45.0) * (255.0 / (224.0 - 45.0)), 0, 255).astype(np.uint8)

    longest = max(w, h)
    if longest < 2200:
        scale = min(1.5, 2250.0 / float(max(1, longest)))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        up = cv2.resize(stretched, (nw, nh), interpolation=cv2.INTER_CUBIC)
    else:
        up = stretched

    bw = (up > 175).astype(np.uint8) * 255
    buf = io.BytesIO()
    Image.fromarray(bw, mode="L").convert("1", dither=Image.Dither.NONE).save(
        buf, format="TIFF", compression="group4"
    )
    return up.shape[1], up.shape[0], buf.getvalue()


def _detect_full_color_book(input_pdf_path: str) -> Tuple[bool, float]:
    """
    Sample up to 12 interior pages (excluding cover) at <=360px to detect full-color
    comics, artbooks, or picture books that should be preserved as crisp RGB PDFs only
    (no deskew, no background whitening, no CCITT binarization, no OCR/EPUB).
    """
    import cv2

    try:
        doc = pymupdf.open(input_pdf_path)
    except Exception:
        return False, 0.0

    try:
        n_pages = len(doc)
        if n_pages <= 1:
            return False, 0.0
        n_sample = min(12, n_pages - 1)
        idxs = sorted({int(x) for x in np.linspace(1, n_pages - 1, n_sample)})
        color_hits = 0
        for idx in idxs:
            page = doc[idx]
            pw, ph = float(page.rect.width), float(page.rect.height)
            zoom = min(1.0, 360.0 / max(1.0, max(pw, ph)))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            vivid_ratio = float(((hsv[:, :, 1] > 38) & (hsv[:, :, 2] > 35)).mean())
            if vivid_ratio >= 0.14:
                color_hits += 1
            del pix, rgb, hsv
        fc_ratio = color_hits / float(max(1, len(idxs)))
        return fc_ratio >= 0.45, fc_ratio
    except Exception:
        return False, 0.0
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)


def _split_slice_worker(
    args: Tuple[str, int, int, str, float, bool, int, int, int, int, int, bool, bool, bool]
) -> Tuple[int, List[Tuple[float, float, bytes, int]], int]:
    """
    Top-level worker for Windows spawn: split a page range into uniform-size, deskewed,
    margin-centered single-page JPEGs/CCITT-G4 TIFFs (fixing 90° outlier spreads automatically),
    or preserve full-color RGB pages losslessly at high JPEG quality when preserve_color_hq=True.
    """
    import cv2

    (
        input_pdf_path,
        start_idx,
        end_idx,
        split_mode,
        aspect_threshold,
        skip_blank,
        render_dpi,
        jpeg_quality,
        max_side_px,
        target_w,
        target_h,
        majority_landscape,
        scan_mode,
        preserve_color_hq,
    ) = args
    doc = pymupdf.open(input_pdf_path)
    base_zoom = render_dpi / 72.0
    out_w_pt = target_w * 72.0 / 150.0
    out_h_pt = target_h * 72.0 / 150.0

    pages_out: List[Tuple[float, float, bytes, int]] = []
    dropped_blanks = 0

    def _finalize_half(rgb_arr: np.ndarray, is_cover: bool, src_idx: int) -> Tuple[float, float, bytes, int]:
        if preserve_color_hq:
            hh, ww = rgb_arr.shape[:2]
            bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                raise RuntimeError("JPEG 인코딩 실패")
            return (ww * 72.0 / 150.0, hh * 72.0 / 150.0, buf.tobytes(), src_idx)
        deskewed = rgb_arr if is_cover else _deskew_rgb_gentle(rgb_arr)
        normed = _normalize_page_canvas(deskewed, target_w, target_h, is_cover=is_cover)
        _, _, img_bytes = _encode_rgb_compact_page(
            normed, is_cover=is_cover, scan_mode=scan_mode, jpeg_quality=jpeg_quality
        )
        return (out_w_pt, out_h_pt, img_bytes, src_idx)

    try:
        for idx in range(start_idx, end_idx):
            page = doc[idx]
            rect = page.rect
            pw, ph = rect.width, rect.height
            aspect = pw / max(1.0, ph)

            native_cap = _get_page_native_zoom_cap(page, pw, ph)
            g_zoom = min(40.0 / 72.0, 480.0 / max(1.0, max(pw, ph)))
            gutter_mat = pymupdf.Matrix(g_zoom, g_zoom)

            # Sideways spread outlier (e.g. Google Drive accidentally saved a 2-page spread as portrait)
            if majority_landscape and aspect <= 0.85:
                full_zoom = min(base_zoom, native_cap, (max_side_px * 1.6) / max(1.0, max(pw, ph)))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(full_zoom, full_zoom), colorspace=pymupdf.csRGB, alpha=False)
                rgb_full = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                del pix
                # Rotate 90° CCW to landscape spread before gutter check (Stage 2 fixes final 90/180/270 if needed)
                rgb_land = cv2.rotate(rgb_full, cv2.ROTATE_90_COUNTERCLOCKWISE)
                gray_land = cv2.cvtColor(rgb_land, cv2.COLOR_RGB2GRAY)
                gx = _find_gutter_x(gray_land)
                left_g = gray_land[:, :gx]
                right_g = gray_land[:, gx:]
                left_blank = skip_blank and _is_blank_page(left_g)
                right_blank = skip_blank and _is_blank_page(right_g)
                if left_blank and right_blank:
                    dropped_blanks += 2
                    continue
                if left_blank:
                    dropped_blanks += 1
                    pages_out.append(_finalize_half(rgb_land[:, gx:], False, idx))
                elif right_blank:
                    dropped_blanks += 1
                    pages_out.append(_finalize_half(rgb_land[:, :gx], False, idx))
                else:
                    pages_out.append(_finalize_half(rgb_land[:, :gx], False, idx))
                    pages_out.append(_finalize_half(rgb_land[:, gx:], False, idx))
                continue

            should_split = (
                split_mode == "always"
                or (split_mode == "auto" and aspect >= aspect_threshold)
            )

            if not should_split:
                if skip_blank:
                    g_pix = page.get_pixmap(matrix=gutter_mat, colorspace=pymupdf.csGRAY, alpha=False)
                    g_arr = np.frombuffer(g_pix.samples, dtype=np.uint8).reshape(g_pix.height, g_pix.width)
                    blank = _is_blank_page(g_arr)
                    del g_pix, g_arr
                    if blank:
                        dropped_blanks += 1
                        continue
                zoom = min(base_zoom, native_cap, max_side_px / max(1.0, max(pw, ph)))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                del pix
                pages_out.append(_finalize_half(rgb, is_cover=(idx == 0), src_idx=idx))
                continue

            # Low-res gutter & blank check (capped to <=480px wide)
            g_pix = page.get_pixmap(matrix=gutter_mat, colorspace=pymupdf.csGRAY, alpha=False)
            g_arr = np.frombuffer(g_pix.samples, dtype=np.uint8).reshape(g_pix.height, g_pix.width)
            gx_small = _find_gutter_x(g_arr)
            gx_ratio = gx_small / max(1.0, float(g_pix.width))
            left_blank = skip_blank and _is_blank_page(g_arr[:, :gx_small])
            right_blank = skip_blank and _is_blank_page(g_arr[:, gx_small:])
            del g_pix, g_arr

            if left_blank and right_blank:
                dropped_blanks += 2
                continue
            if left_blank:
                dropped_blanks += 1
            if right_blank:
                dropped_blanks += 1

            gutter_pt = rect.x0 + pw * gx_ratio
            halves = []
            if not left_blank:
                halves.append((pymupdf.Rect(rect.x0, rect.y0, gutter_pt, rect.y1), False))
            if not right_blank:
                # Right half of page 0 is often the book cover when left half is blank
                halves.append((pymupdf.Rect(gutter_pt, rect.y0, rect.x1, rect.y1), (idx == 0 and left_blank)))

            for clip, is_cov in halves:
                zoom = min(base_zoom, native_cap, max_side_px / max(1.0, max(clip.width, clip.height)))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csRGB, alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                del pix
                pages_out.append(_finalize_half(rgb, is_cover=is_cov, src_idx=idx))
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)

    return start_idx, pages_out, dropped_blanks


def split_spread_pdf_parallel(
    input_pdf_path: str,
    output_pdf_path: str,
    split_mode: str = "auto",
    aspect_threshold: float = 1.22,
    skip_blank: bool = True,
    render_dpi: int = 160,
    jpeg_quality: int = 78,
    max_side_px: int = 1600,
    workers: int = 8,
    scan_mode: bool = False,
    preserve_color_hq: bool = False,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[str, int]:
    """Split a captured 2-page-spread PDF into uniform-size, deskewed, centered single pages."""
    t0 = time.time()
    src = pymupdf.open(input_pdf_path)
    total_src = len(src)

    # Detect majority orientation & compute clean uniform single-page target canvas
    landscape_cnt = 0
    single_aspects: List[float] = []
    native_heights: List[float] = []
    for i in range(total_src):
        p = src[i]
        pw, ph = float(p.rect.width), float(p.rect.height)
        asp = pw / max(1.0, ph)
        if asp >= aspect_threshold:
            landscape_cnt += 1
            single_aspects.append((pw * 0.5) / max(1.0, ph))
        elif asp <= 0.85:
            single_aspects.append(asp)
        else:
            single_aspects.append(asp)
        imgs = p.get_images(full=True)
        if len(imgs) == 1 and imgs[0][3] > 0:
            iw, ih = float(imgs[0][2]), float(imgs[0][3])
            native_heights.append(min(iw, ih) if asp >= aspect_threshold else ih)
        else:
            native_heights.append(ph * (render_dpi / 72.0))
    src.close()

    majority_landscape = (landscape_cnt / max(1, total_src)) >= 0.75 and split_mode != "never"
    med_aspect = float(np.median(single_aspects)) if single_aspects else 0.72
    if majority_landscape:
        med_aspect = max(0.58, min(0.90, med_aspect))
    med_h = float(np.median(native_heights)) if native_heights else 1350.0
    if med_aspect <= 1.0:
        target_h = int(max(1050, min(max_side_px, round(med_h))))
        target_w = int(max(680, min(max_side_px, round(target_h * med_aspect))))
    else:
        target_w = int(max(1050, min(max_side_px, round(med_h * med_aspect))))
        target_h = int(max(680, min(max_side_px, round(target_w / max(0.5, med_aspect)))))
    if preserve_color_hq:
        print(f"🎨 풀컬러 원본 보존 분할: 최대 {max_side_px}px, JPEG Q{jpeg_quality} (색감/화질/비율 그대로 유지)")
    else:
        print(f"📐 페이지 규격 통일: {target_w}×{target_h}px (기울기 보정 · 여백 중앙 정렬, 가로 양면={majority_landscape})")

    eff_workers = max(1, min(workers, total_src))
    slice_size = max(1, (total_src + eff_workers - 1) // eff_workers)
    tasks = [
        (
            input_pdf_path,
            s,
            min(s + slice_size, total_src),
            split_mode,
            aspect_threshold,
            skip_blank,
            render_dpi,
            jpeg_quality,
            max_side_px,
            target_w,
            target_h,
            majority_landscape,
            scan_mode,
            preserve_color_hq,
        )
        for s in range(0, total_src, slice_size)
    ]

    results_by_start: Dict[int, List[Tuple[float, float, bytes]]] = {}
    total_dropped = 0
    done_src = 0

    def _emit(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb({
                "stage": "split",
                "percent": round(pct, 1),
                "done": done_src,
                "total": total_src,
                "dropped_blanks": total_dropped,
                "message": msg,
            })

    _emit(0, f"양면 → 단면 병렬 분할 시작 ({total_src}장)")

    with tqdm(total=total_src, desc="1/4 양면→단면 병렬 분할", unit="장") as pbar:
        if eff_workers == 1:
            for t in tasks:
                s_idx, pages_out, dropped = _split_slice_worker(t)
                results_by_start[s_idx] = pages_out
                total_dropped += dropped
                cnt = t[2] - t[1]
                done_src += cnt
                pbar.update(cnt)
                _emit(15.0 * done_src / max(1, total_src), f"양면 분할 중 ({done_src}/{total_src}장, 빈 페이지 {total_dropped}장 제거)")
        else:
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                fut_map = {pool.submit(_split_slice_worker, t): (t[2] - t[1]) for t in tasks}
                for fut in as_completed(fut_map):
                    s_idx, pages_out, dropped = fut.result()
                    results_by_start[s_idx] = pages_out
                    total_dropped += dropped
                    cnt = fut_map[fut]
                    done_src += cnt
                    pbar.update(cnt)
                    _emit(15.0 * done_src / max(1, total_src), f"양면 분할 중 ({done_src}/{total_src}장, 빈 페이지 {total_dropped}장 제거)")

    out = pymupdf.open()
    spread_pairs: List[List[int]] = []
    prev_src_idx: Optional[int] = None
    out_i = 0
    for s_idx in sorted(results_by_start.keys()):
        for w_pt, h_pt, jpg_bytes, src_idx in results_by_start[s_idx]:
            page = out.new_page(width=w_pt, height=h_pt)
            page.insert_image(pymupdf.Rect(0, 0, w_pt, h_pt), stream=jpg_bytes)
            if prev_src_idx is not None and src_idx == prev_src_idx:
                spread_pairs.append([out_i - 1, out_i])
                prev_src_idx = None
            else:
                prev_src_idx = src_idx
            out_i += 1
    out.set_metadata({"keywords": "spread_pairs=" + json.dumps(spread_pairs)})
    out.save(output_pdf_path, garbage=3, deflate=True)
    total_pages = len(out)
    out.close()
    results_by_start.clear()
    pymupdf.TOOLS.store_shrink(100)
    gc.collect()

    elapsed = time.time() - t0
    msg = f"단면 분할 완료: {total_pages}페이지 (빈 페이지 {total_dropped}장 제거, {elapsed:.1f}초)"
    print(f"✅ {msg}")
    _emit(15.0, msg)
    return output_pdf_path, total_pages


# ---------------------------------------------------------------------------
# Physical Book / Camera Scan Helpers (Google Drive Scans & Phone Photos)
# ---------------------------------------------------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _natural_sort_key(path: str) -> List[Any]:
    name = os.path.basename(path)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _estimate_skew_angle(binary_inv: np.ndarray) -> float:
    import cv2

    h, w = binary_inv.shape
    kernel_w = max(15, min(41, w // 45))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(binary_inv, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: List[float] = []
    min_w = max(40.0, w * 0.04)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 250:
            continue
        (_, _), (rw, rh), ang = cv2.minAreaRect(cnt)
        if rw <= 0 or rh <= 0:
            continue
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        if long_side < min_w or short_side < 6 or (long_side / short_side) < 2.2:
            continue
        if rw < rh:
            skew = ang - 90.0
        else:
            skew = ang
        while skew > 45.0:
            skew -= 90.0
        while skew < -45.0:
            skew += 90.0
        angles.append(float(skew))

    if len(angles) >= 3:
        return float(np.median(angles))

    pts = cv2.findNonZero(binary_inv)
    if pts is None or len(pts) < 100:
        return 0.0
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    skew = (ang - 90.0) if rw < rh else ang
    while skew > 45.0:
        skew -= 90.0
    while skew < -45.0:
        skew += 90.0
    return float(skew)


def _enhance_camera_scan(bgr: np.ndarray) -> np.ndarray:
    """
    Preprocess physical book / Google Drive camera scans before OCR:
      1. LAB illumination & shadow normalization (fast downscaled background division) + CLAHE
      2. Gentle text-line auto-deskew (rotates only for 0.5° <= |angle| <= 7.0°, white border fill)
      3. Mild unsharp mask for crisper Korean Hangul strokes
    """
    import cv2

    # Fast-skip pages already whitened & sharpened/binarized during Stage 1
    g_chk = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float((g_chk > 245).mean()) > 0.72 and float((g_chk < 30).mean()) > 0.01:
        return np.ascontiguousarray(bgr)

    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Estimate illumination background on an 8x downscaled L channel (fast & ignores thin strokes)
    ds_w = max(32, w // 8)
    ds_h = max(32, h // 8)
    l_small = cv2.resize(l_ch, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    # Morphological close removes dark text strokes so only paper lighting / shadow remains
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg_small = cv2.morphologyEx(l_small, cv2.MORPH_CLOSE, close_k)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=7.0)
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    norm_l = np.clip((l_ch.astype(np.float32) / np.maximum(bg_full.astype(np.float32), 20.0)) * 244.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    norm_l = clahe.apply(norm_l)

    # Gently neutralize yellow/warm camera paper cast while preserving ink contrast
    a_norm = np.clip(128.0 + (a_ch.astype(np.float32) - 128.0) * 0.35, 0, 255).astype(np.uint8)
    b_norm = np.clip(128.0 + (b_ch.astype(np.float32) - 128.0) * 0.35, 0, 255).astype(np.uint8)
    enhanced = cv2.cvtColor(cv2.merge([norm_l, a_norm, b_norm]), cv2.COLOR_LAB2BGR)

    # Gentle auto-deskew using text-line contours
    _, bin_inv = cv2.threshold(norm_l, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    angle = _estimate_skew_angle(bin_inv)
    if 0.5 <= abs(angle) <= 7.0:
        center = (w * 0.5, h * 0.5)
        rot = cv2.getRotationMatrix2D(center, angle, 1.0)
        enhanced = cv2.warpAffine(
            enhanced,
            rot,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    # Mild unsharp mask
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.32, blur, -0.32, 0)
    return np.ascontiguousarray(sharpened)


def images_to_pdf(
    image_paths: List[str],
    out_pdf_path: str,
    max_side: int = 2400,
    jpeg_quality: int = 90,
) -> str:
    """Bundle multiple phone camera photos (EXIF-corrected, natural-sorted) into a single PDF."""
    sorted_paths = sorted(
        [p for p in image_paths if os.path.isfile(p)],
        key=_natural_sort_key,
    )
    if not sorted_paths:
        raise ValueError("PDF로 묶을 이미지 파일이 없습니다.")

    out_dir = os.path.dirname(os.path.abspath(out_pdf_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    doc = pymupdf.open()
    try:
        for img_path in sorted_paths:
            with Image.open(img_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    rgba = img.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    img = bg
                elif img.mode != "RGB":
                    img = img.convert("RGB")

                iw, ih = img.size
                longest = max(iw, ih)
                if longest > max_side:
                    scale = max_side / float(longest)
                    img = img.resize(
                        (max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))),
                        Image.Resampling.LANCZOS,
                    )
                    iw, ih = img.size

                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
                jpg_bytes = buf.getvalue()

            w_pt = iw * 72.0 / 200.0
            h_pt = ih * 72.0 / 200.0
            page = doc.new_page(width=w_pt, height=h_pt)
            page.insert_image(pymupdf.Rect(0, 0, w_pt, h_pt), stream=jpg_bytes)

        doc.save(out_pdf_path, garbage=3, deflate=True)
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)
        gc.collect()

    return out_pdf_path


# ---------------------------------------------------------------------------
# Stage 2: Multi-Process RapidOCR Korean (OpenVINO / ONNX)
# ---------------------------------------------------------------------------
_WORKER_OCR_ENGINE = None
_WORKER_BACKEND = None


def _build_rapidocr_engine(backend: str, threads_per_worker: int = 2, scan_mode: bool = False):
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    engine_type = EngineType.OPENVINO if backend == "openvino" else EngineType.ONNXRUNTIME
    params: Dict[str, Any] = {
        # Keep use_cls=False: RapidOCR's CJK cls model frequently mis-flips bold Korean headings 180°.
        # Camera photo orientation is handled reliably via EXIF transpose in images_to_pdf().
        "Global.use_cls": False,
        "Global.log_level": "error",
        "Global.text_score": 0.40,
        "Det.engine_type": engine_type,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.MOBILE,
        "Det.limit_side_len": 1280 if scan_mode else 960,
        "Det.limit_type": "max",
        "Rec.engine_type": engine_type,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.KOREAN,
        "Rec.rec_batch_num": 16,
    }
    if backend == "openvino":
        params["EngineConfig.openvino.inference_num_threads"] = threads_per_worker
        params["EngineConfig.openvino.inference_precision_hint"] = "f32"
        params["EngineConfig.openvino.num_streams"] = 1
    else:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads_per_worker
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        params["EngineConfig.onnxruntime.enable_cpu_mem_arena"] = False

    return RapidOCR(params=params)


def _init_ocr_worker(backend: str, threads_per_worker: int, scan_mode: bool = False) -> None:
    global _WORKER_OCR_ENGINE, _WORKER_BACKEND
    # Pin BLAS/OpenMP threads per worker so N workers never thrash 18 logical CPUs
    t_str = str(max(1, threads_per_worker))
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str
    _WORKER_BACKEND = backend
    _WORKER_OCR_ENGINE = _build_rapidocr_engine(backend, threads_per_worker, scan_mode=scan_mode)


def _select_and_prewarm_backend(requested_backend: str = "auto", scan_mode: bool = False) -> str:
    """
    Pre-warm RapidOCR model weights ONCE in the main process before spawning workers
    so parallel workers never race on model downloads.
    """
    candidates = ["openvino", "onnx"] if requested_backend == "auto" else [requested_backend]
    dummy = np.full((64, 160, 3), 255, dtype=np.uint8)
    last_err = None

    for cand in candidates:
        try:
            mode_label = " · SCAN" if scan_mode else ""
            print(f"🔧 OCR 엔진 초기화 및 모델 확인 중 ({cand.upper()} · PP-OCRv5 Korean{mode_label})...")
            eng = _build_rapidocr_engine(cand, threads_per_worker=2, scan_mode=scan_mode)
            _ = eng(dummy)
            del eng
            gc.collect()
            print(f"✅ OCR 엔진 준비 완료: {cand.upper()} (PP-OCRv5 Korean Mobile{mode_label})")
            return cand
        except Exception as exc:
            last_err = exc
            print(f"⚠️ {cand.upper()} 초기화 실패: {exc}")

    raise RuntimeError(f"사용 가능한 OCR 엔진을 초기화하지 못했습니다: {last_err}")


_FOOTNOTE_BOX_RE = re.compile(r"^(?:\d{1,3}\)?|\[\d{1,3}\]|\(\d{1,3}\))$")
_VIEWER_FOOTER_INLINE_RE = re.compile(r"\s*[ⓘiI1l]?\s*\d{1,3}\s*%\s*/[^\n]{0,80}")
_DANGLING_HEADING_START_RE = re.compile(
    r"^(?:하기|들은|록|님의|해서|리가|족과|함으로|러므로|령을|임이|식하자|기를|도하라|것이다|의한다|인\b|야\s|신\s+후|수\s+있는가|고\s+있는가|"
    r"(?:을|를|은|는|의|에|에서|에게|으로|로|와|과|도|만|며|면|지만|는데|습니다|니다|었다|았다|였다)(?:\s|$))"
)
_SENTENCE_END_FN_RE = re.compile(r"(?:다|요|죠|라|까|가|자|나|네|세|소|오|어|아|지|게|고|며|면)\s*[.?!…]\s*(?:[”’\"']\s*)?(?:\d{1,3}\)?\s*)?$")
_HEADING_VALID_PREFIX_RE = re.compile(
    r"^(?:제\s*\d+\s*[부편권장절]|Part\s+[IVX\d]+|Chapter\s+\d+|(?:I{1,3}|IV|V|VI{0,3})[A-F](?:[\s.|:\-]|$)|부록|\d+\s*[.|:\)]\s*\S)",
    re.IGNORECASE,
)


def _is_footnote_box(txt: str) -> bool:
    return bool(_FOOTNOTE_BOX_RE.match((txt or "").strip()))


def _strip_trailing_fn_marker(txt: str) -> str:
    return re.sub(r"\s*\d{1,3}\)\s*$", "", (txt or "").strip()).strip()


def _is_probable_heading(txt: str) -> bool:
    """Reject body sentences, footnote fragments, URLs, viewer footers, and tiny ASCII logos."""
    t = (txt or "").strip()
    if not t or len(t) < 2 or len(t) > 75:
        return False
    if _VIEWER_FOOTER_RE.match(t) or re.search(r"\d{1,3}\s*%\s*/", t):
        return False
    if re.search(r"(?:https?://|www\.)", t, re.IGNORECASE):
        return False
    if re.fullmatch(r"[\d\s\-·|/.,:;!?()\[\]\"'“”‘’]+", t):
        return False
    # Tiny pure-ASCII publisher logos (e.g. "IVp"), while keeping Roman part markers like "IIB"
    if re.fullmatch(r"[A-Za-z]{2,4}", t) and not re.fullmatch(r"(?:I{1,3}|IV|V|VI{0,3})[A-F]?", t):
        return False

    t_clean = _strip_trailing_fn_marker(t)
    if not t_clean or len(t_clean) < 2:
        return False

    has_prefix = bool(_HEADING_VALID_PREFIX_RE.match(t_clean))
    # Reject explicit sentence endings with punctuation or quoted sentence endings
    if _SENTENCE_END_FN_RE.search(t) or re.search(r"[.?!…]\s*[”’\"']?\s*\d{0,3}\)?$", t):
        if not (has_prefix and re.fullmatch(r"(?:제\s*\d+\s*장|\d+\.)", t_clean)):
            # Allow numbered items ending in '?' only if they look like section headings; reject prose questions
            if not re.search(r"\?\s*$", t_clean) or len(t_clean) < 12 or re.search(r"(?:있는가|무엇인가|인가|는가)\?$", t_clean):
                return False
    if re.search(r"[”’\"']\s*\d{1,3}\)?$", t):
        return False
    if not has_prefix and _DANGLING_HEADING_START_RE.match(t_clean):
        return False
    # Reject lines that look like a Korean sentence ending in a period-less verb fragment + footnote
    if not has_prefix and re.search(r"\d{1,3}\)$", t) and re.search(r"(?:다|요|라|함|됨)\s*\d{1,3}\)$", t):
        return False
    # Reject trailing unmatched comma or quote-inside-prose
    if t_clean.endswith((",", ";")):
        return False
    return True


def _rapidocr_output_to_markdown(
    output: Any,
    page_height: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Convert RapidOCROutput (.boxes, .txts, .scores) into structured Markdown + heading bbox metadata.
    - Drops isolated running headers / page numbers in top/bottom 6% margin & viewer progress footers
    - Excludes superscript footnote markers from line height calculation (prevents fake headings!)
    - Preserves intra-page line breaks so Stage 3 repairs EVERY wrapped Korean seam
    - Merges consecutive wrapped heading lines & filters out probable non-headings
    """
    boxes = getattr(output, "boxes", None)
    txts = getattr(output, "txts", None)
    scores = getattr(output, "scores", None)

    if boxes is None or txts is None or len(txts) == 0:
        return "", []

    items = []
    for i, (bbox, text) in enumerate(zip(boxes, txts)):
        txt = str(text or "").strip()
        conf = float(scores[i]) if scores is not None and i < len(scores) else 1.0
        if not txt or conf < 0.35:
            continue
        pts = np.asarray(bbox, dtype=np.float32)
        ys = pts[:, 1]
        xs = pts[:, 0]
        y0, y1 = float(ys.min()), float(ys.max())
        x0, x1 = float(xs.min()), float(xs.max())
        h = max(1.0, y1 - y0)
        yc = (y0 + y1) * 0.5

        is_margin = (yc < page_height * 0.06) or (yc > page_height * 0.94)
        if is_margin and (re.fullmatch(r"[\d\-\s/·|]+", txt) or len(txt) <= 18):
            continue
        is_viewer_band = (yc < page_height * 0.08) or (yc > page_height * 0.90)
        if is_viewer_band and (re.search(r"\b\d{1,3}\s*%", txt) or re.search(r"\b\d{1,4}\s*/\s*\d{1,4}\b", txt)):
            continue

        items.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "yc": yc, "h": h, "text": txt})

    if not items:
        return "", []

    items.sort(key=lambda it: (it["yc"], it["x0"]))
    lines: List[Dict[str, Any]] = []
    for it in items:
        placed = False
        for line in reversed(lines[-4:]):
            tol = max(it["h"], line["h"]) * 0.55
            if abs(it["yc"] - line["yc"]) <= tol:
                line["items"].append(it)
                line["y0"] = min(line["y0"], it["y0"])
                line["y1"] = max(line["y1"], it["y1"])
                line["yc"] = (line["y0"] + line["y1"]) * 0.5
                if not _is_footnote_box(it["text"]):
                    line["h"] = max(line["h"], it["h"])
                placed = True
                break
        if not placed:
            lines.append({
                "items": [it],
                "y0": it["y0"],
                "y1": it["y1"],
                "yc": it["yc"],
                "h": it["h"],
            })

    line_rows = []
    for line in lines:
        line["items"].sort(key=lambda it: it["x0"])
        joined = " ".join(it["text"] for it in line["items"]).strip()
        if not joined:
            continue
        if _VIEWER_FOOTER_RE.match(joined):
            continue
        non_fn_h = [it["h"] for it in line["items"] if not _is_footnote_box(it["text"])]
        use_h = float(np.median(non_fn_h if non_fn_h else [it["h"] for it in line["items"]]))
        line_rows.append({
            "text": joined,
            "x0": min(it["x0"] for it in line["items"]),
            "x1": max(it["x1"] for it in line["items"]),
            "y0": line["y0"],
            "y1": line["y1"],
            "h": use_h,
        })

    if not line_rows:
        return "", []

    median_h = float(np.median([r["h"] for r in line_rows]))
    body_rows = [r for r in line_rows if len(r["text"]) >= 12]
    if len(body_rows) >= 3:
        body_left = float(np.percentile([r["x0"] for r in body_rows], 15))
        body_right = float(np.percentile([r["x1"] for r in body_rows], 85))
    else:
        body_left = min(r["x0"] for r in line_rows)
        body_right = max(r["x1"] for r in line_rows)
    body_width = max(0.0, body_right - body_left)

    blocks: List[str] = []
    headings_meta: List[Dict[str, Any]] = []
    cur_para: List[str] = []
    prev_y1 = None
    prev_row = None
    prev_heading: Optional[Dict[str, Any]] = None
    safe_page_h = max(1.0, float(page_height))

    def flush_para():
        if cur_para:
            # Keep intra-page newlines so clean_korean_markdown repairs EVERY wrapped seam
            blocks.append("\n".join(cur_para).strip())
            cur_para.clear()

    for row in line_rows:
        ratio = row["h"] / max(1.0, median_h)
        gap = (row["y0"] - prev_y1) if prev_y1 is not None else 0.0
        txt = row["text"]

        if _SCENE_BREAK_RE.match(txt) or _ROMAN_DIVIDER_RE.match(txt):
            flush_para()
            prev_heading = None
            blocks.append(txt)
            prev_y1 = row["y1"]
            prev_row = row
            continue

        is_big_candidate = ratio >= 1.18 and len(txt) <= 85 and _is_probable_heading(txt)
        if is_big_candidate:
            # Merge consecutive wrapped heading lines of similar font height
            if (
                prev_heading is not None
                and 0.78 <= (prev_heading["h"] / max(1.0, row["h"])) <= 1.28
                and gap <= max(prev_heading["h"], row["h"]) * 1.25
                and len(prev_heading["title"]) + len(txt) <= 90
            ):
                merged_title = _join_korean_seam(prev_heading["title"], txt, kiwi=None)
                level_mark = "#" if prev_heading["ratio"] >= 1.40 else "##"
                blocks[-1] = f"{level_mark} {merged_title}"
                prev_heading["title"] = merged_title
                prev_heading["y1"] = row["y1"]
                headings_meta[-1]["title"] = merged_title
                prev_y1 = row["y1"]
                prev_row = row
                continue

            flush_para()
            level_mark = "#" if ratio >= 1.40 else "##"
            blocks.append(f"{level_mark} {txt}")
            headings_meta.append({
                "title": txt,
                "line_h_ratio": round(row["h"] / safe_page_h, 5),
                "y_ratio": round(row["y0"] / safe_page_h, 4),
            })
            prev_heading = {"title": txt, "h": row["h"], "ratio": ratio, "y1": row["y1"]}
        else:
            prev_heading = None
            is_gap_break = prev_y1 is not None and gap > median_h * 1.25
            is_indent_break = (
                bool(cur_para)
                and body_width > median_h * 8
                and (row["x0"] - body_left) >= median_h * 0.55
            )
            is_short_end_break = (
                bool(cur_para)
                and prev_row is not None
                and body_width > median_h * 8
                and (body_right - prev_row["x1"]) >= median_h * 2.8
                and bool(_SENTENCE_END_RE.search(prev_row["text"]))
            )
            if is_gap_break or is_indent_break or is_short_end_break:
                flush_para()
            cur_para.append(txt)

        prev_y1 = row["y1"]
        prev_row = row

    flush_para()
    return "\n\n".join(blocks).strip(), headings_meta


def _score_ocr_orientation(out: Any) -> Tuple[float, float, int]:
    """
    Score OCR output quality to distinguish upright horizontal Korean text from 90°/180°/270° rotated pages.
    Includes horizontal box aspect ratio so 180° upright cleanly beats 270° sideways vertical text.
    """
    boxes = getattr(out, "boxes", None)
    txts = getattr(out, "txts", None)
    scores = getattr(out, "scores", None)
    if txts is None or len(txts) == 0:
        return 0.0, 0.0, 0
    full = "".join(str(t) for t in txts if t)
    if not full:
        return 0.0, 0.0, 0
    hangul = len(re.findall(r"[가-힣]", full))
    non_space = max(1, len(full.replace(" ", "")))
    hangul_ratio = hangul / float(non_space)
    mean_conf = float(np.mean(scores)) if scores is not None and len(scores) > 0 else 0.0

    horiz_cnt = 0
    total_boxes = 0
    if boxes is not None:
        for b in boxes:
            pts = np.asarray(b, dtype=np.float32)
            bw = float(pts[:, 0].max() - pts[:, 0].min())
            bh = float(pts[:, 1].max() - pts[:, 1].min())
            total_boxes += 1
            if bw >= bh * 0.9:
                horiz_cnt += 1
    horiz_ratio = (horiz_cnt / float(total_boxes)) if total_boxes > 0 else 1.0
    q = mean_conf * (0.35 + 0.65 * hangul_ratio) * (0.20 + 0.80 * horiz_ratio) * min(1.0, len(full) / 20.0)
    return q, mean_conf, len(full)


def _apply_page_rotations_to_pdf(
    split_pdf_path: str,
    fix_rotations: Dict[int, int],
    scan_mode: bool = False,
    swap_pairs: Optional[List[Tuple[int, int]]] = None,
) -> None:
    """
    Physically rotate upside-down / sideways pages (90/180/270° CW) in split_pdf_path,
    optionally swap left/right halves of 180°-inverted 2-page spreads,
    re-normalize rotated pages onto the book's exact uniform canvas size, and save atomically.
    """
    import cv2

    swap_list = list(swap_pairs or [])
    if not fix_rotations and not swap_list:
        return
    if fix_rotations:
        print(f"🔄 회전 페이지 자동 교정 중: {len(fix_rotations)}페이지 ({sorted(p + 1 for p in fix_rotations.keys())})")
    if swap_list:
        print(f"🔀 180° 뒤집힌 양면 좌우 순서 교정: {[(a + 1, b + 1) for a, b in swap_list]}")
    rot_map = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    doc = pymupdf.open(split_pdf_path)
    out_doc = pymupdf.open()
    try:
        n_pages = len(doc)
        meta_kw = (doc.metadata or {}).get("keywords") or ""
        page_order = list(range(n_pages))
        for a, b in swap_list:
            if 0 <= a < n_pages and 0 <= b < n_pages and a != b:
                page_order[a], page_order[b] = page_order[b], page_order[a]

        ref_rect = doc[0].rect
        ref_w_pt, ref_h_pt = float(ref_rect.width), float(ref_rect.height)
        target_w = int(round(ref_w_pt * 150.0 / 72.0))
        target_h = int(round(ref_h_pt * 150.0 / 72.0))

        for out_pos, src_idx in enumerate(page_order):
            if src_idx not in fix_rotations:
                out_doc.insert_pdf(doc, from_page=src_idx, to_page=src_idx)
                continue
            deg = int(fix_rotations[src_idx]) % 360
            page = doc[src_idx]
            pix = page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            del pix
            if deg in rot_map:
                rgb = cv2.rotate(rgb, rot_map[deg])
            rgb = _deskew_rgb_gentle(rgb)
            rgb = _normalize_page_canvas(rgb, target_w, target_h, is_cover=(out_pos == 0))
            _, _, img_bytes = _encode_rgb_compact_page(
                rgb, is_cover=(out_pos == 0), scan_mode=scan_mode, jpeg_quality=76
            )
            np_page = out_doc.new_page(width=ref_w_pt, height=ref_h_pt)
            np_page.insert_image(pymupdf.Rect(0, 0, ref_w_pt, ref_h_pt), stream=img_bytes)

        if meta_kw:
            out_doc.set_metadata({"keywords": meta_kw})
        tmp_path = f"{split_pdf_path}.rot.tmp"
        out_doc.save(tmp_path, garbage=3, deflate=True)
    finally:
        out_doc.close()
        doc.close()
        pymupdf.TOOLS.store_shrink(100)
    os.replace(tmp_path, split_pdf_path)
    print(f"✅ 회전·순서 교정 완료: 회전 {len(fix_rotations)}쪽, 순서 스왑 {len(swap_list)}쌍!")


def _ocr_chunk_worker(args: Tuple[str, int, int, int, int, str, bool]) -> Tuple[int, int, int, float]:
    """Top-level worker: OCR one page chunk with zero-overhead 0/90/180/270 auto-orientation check."""
    import cv2

    split_pdf_path, chunk_idx, start_p, end_p, render_dpi, cp_path, scan_mode = args
    global _WORKER_OCR_ENGINE

    t0 = time.time()
    base_zoom = render_dpi / 72.0
    max_ocr_side = 2000 if scan_mode else 1600
    doc = pymupdf.open(split_pdf_path)

    per_page_md: List[str] = []
    headings_meta: List[Dict[str, Any]] = []
    page_rotations: Dict[str, int] = {}

    try:
        for local_idx, p_idx in enumerate(range(start_p, end_p)):
            page = doc[p_idx]
            rect = page.rect
            eff_zoom = min(base_zoom, max_ocr_side / max(1.0, max(rect.width, rect.height)))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(eff_zoom, eff_zoom), colorspace=pymupdf.csRGB, alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            h_px = pix.height
            del pix, rgb

            if scan_mode:
                bgr = _enhance_camera_scan(bgr)

            best_out = _WORKER_OCR_ENGINE(bgr)
            best_h = h_px
            best_deg = 0
            q0, conf0, chars0 = _score_ocr_orientation(best_out)
            best_q = q0

            # Only test rotations when the 0° OCR genuinely failed (almost no readable Hangul/text)
            # Never flip pages that already read cleanly at 0°!
            if (conf0 < 0.65 and chars0 < 40) or (q0 < 0.35 and chars0 < 25):
                best_conf = conf0
                for deg, code in (
                    (180, cv2.ROTATE_180),
                    (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
                    (90, cv2.ROTATE_90_CLOCKWISE),
                ):
                    rot_bgr = np.ascontiguousarray(cv2.rotate(bgr, code))
                    rot_out = _WORKER_OCR_ENGINE(rot_bgr, use_cls=False)
                    rq, rconf, rchars = _score_ocr_orientation(rot_out)
                    if rq > best_q + 0.25 and rconf >= 0.82 and rchars >= max(30, chars0 * 2):
                        best_q = rq
                        best_conf = rconf
                        best_out = rot_out
                        best_h = rot_bgr.shape[0]
                        best_deg = deg
                    del rot_bgr
                if best_deg != 0:
                    page_rotations[str(local_idx)] = best_deg
            del bgr

            page_md, page_h_meta = _rapidocr_output_to_markdown(best_out, best_h)
            per_page_md.append(page_md)
            for hm in page_h_meta:
                hm["page_offset"] = local_idx
                headings_meta.append(hm)
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)

    payload = {
        "start_page": start_p,
        "end_page": end_p,
        "per_page_md": per_page_md,
        "image_files": {},
        "headings_meta": headings_meta,
        "page_rotations": page_rotations,
    }
    tmp_cp = f"{cp_path}.tmp"
    with open(tmp_cp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp_cp, cp_path)

    return chunk_idx, start_p, end_p, time.time() - t0


def run_rapidocr_parallel(
    split_pdf_path: str,
    work_dir: str,
    chunk_pages: int = 20,
    workers: int = 8,
    backend: str = "auto",
    render_dpi: int = 160,
    resume: bool = True,
    scan_mode: bool = False,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    chunk_pages = max(1, int(chunk_pages))
    chunks_dir = os.path.join(work_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    doc = pymupdf.open(split_pdf_path)
    total_pages = len(doc)
    doc.close()

    ranges = [
        (start, min(start + chunk_pages, total_pages))
        for start in range(0, total_pages, chunk_pages)
    ]
    num_chunks = len(ranges)

    def chunk_path(idx: int) -> str:
        return os.path.join(chunks_dir, f"chunk_{idx:04d}.json")

    missing = [
        (idx, s, e)
        for idx, (s, e) in enumerate(ranges)
        if not resume or not os.path.exists(chunk_path(idx))
    ]
    already_done_pages = sum(
        (e - s) for idx, (s, e) in enumerate(ranges) if (idx, s, e) not in missing
    )

    if not missing:
        print(f"⏭️ 모든 청크({num_chunks}개, {total_pages}페이지) 체크포인트 완료 → OCR 생략!")
        if progress_cb:
            progress_cb({
                "stage": "ocr",
                "percent": 80.0,
                "done": total_pages,
                "total": total_pages,
                "speed": 0.0,
                "message": "기존 체크포인트 완료됨 (OCR 재사용)",
            })
    else:
        if progress_cb:
            progress_cb({
                "stage": "ocr",
                "percent": 15.0 + 65.0 * (already_done_pages / max(1, total_pages)),
                "done": already_done_pages,
                "total": total_pages,
                "speed": 0.0,
                "message": "OCR 모델 준비 중 (PP-OCRv5 Korean" + (" · 스캔 보정" if scan_mode else "") + ")...",
            })
        chosen_backend = _select_and_prewarm_backend(backend, scan_mode=scan_mode)
        cpu_count = os.cpu_count() or 4
        eff_workers = max(1, min(workers, len(missing), cpu_count))
        threads_per_worker = max(1, min(2, cpu_count // eff_workers))

        mode_tag = " | 스캔 보정=ON" if scan_mode else ""
        print(
            f"2/4 병렬 RapidOCR 시작: {num_chunks - len(missing)}/{num_chunks} 완료, "
            f"{len(missing)}개 청크 남음 | 워커={eff_workers}개 (워커당 스레드={threads_per_worker}) | "
            f"백엔드={chosen_backend.upper()}{mode_tag}"
        )

        t_start = time.time()
        pages_done_now = 0
        tasks = [
            (split_pdf_path, idx, s, e, render_dpi, chunk_path(idx), scan_mode)
            for idx, s, e in missing
        ]

        total_missing_pages = sum(e - s for _, s, e in missing)
        with tqdm(total=total_missing_pages, desc=f"2/4 병렬 OCR ({chosen_backend.upper()})", unit="쪽") as pbar:
            if eff_workers == 1:
                _init_ocr_worker(chosen_backend, threads_per_worker, scan_mode)
                for t in tasks:
                    _, s, e, _ = _ocr_chunk_worker(t)
                    cnt = e - s
                    pages_done_now += cnt
                    elapsed = max(0.01, time.time() - t_start)
                    spd = pages_done_now / elapsed
                    pbar.set_postfix(speed=f"{spd:.2f}쪽/초")
                    pbar.update(cnt)
                    if progress_cb:
                        cum = already_done_pages + pages_done_now
                        progress_cb({
                            "stage": "ocr",
                            "percent": round(15.0 + 65.0 * (cum / max(1, total_pages)), 1),
                            "done": cum,
                            "total": total_pages,
                            "speed": round(spd, 2),
                            "message": f"병렬 OCR 중 ({chosen_backend.upper()} · {eff_workers}워커{' · 스캔 보정' if scan_mode else ''}) — {cum}/{total_pages}쪽 ({spd:.2f}쪽/초)",
                        })
            else:
                with ProcessPoolExecutor(
                    max_workers=eff_workers,
                    initializer=_init_ocr_worker,
                    initargs=(chosen_backend, threads_per_worker, scan_mode),
                ) as pool:
                    futs = [pool.submit(_ocr_chunk_worker, t) for t in tasks]
                    for fut in as_completed(futs):
                        _, s, e, _ = fut.result()
                        cnt = e - s
                        pages_done_now += cnt
                        elapsed = max(0.01, time.time() - t_start)
                        spd = pages_done_now / elapsed
                        pbar.set_postfix(speed=f"{spd:.2f}쪽/초")
                        pbar.update(cnt)
                        if progress_cb:
                            cum = already_done_pages + pages_done_now
                            progress_cb({
                                "stage": "ocr",
                                "percent": round(15.0 + 65.0 * (cum / max(1, total_pages)), 1),
                                "done": cum,
                                "total": total_pages,
                                "speed": round(spd, 2),
                                "message": f"병렬 OCR 중 ({chosen_backend.upper()} · {eff_workers}워커{' · 스캔 보정' if scan_mode else ''}) — {cum}/{total_pages}쪽 ({spd:.2f}쪽/초)",
                            })

        total_elapsed = max(0.01, time.time() - t_start)
        print(
            f"✅ 병렬 OCR 완료: {pages_done_now}페이지 / {total_elapsed:.1f}초 "
            f"(평균 {pages_done_now / total_elapsed:.2f}쪽/초, {total_elapsed / max(1, pages_done_now):.2f}초/쪽)"
        )

    all_per_page_md: List[str] = []
    all_headings_meta: List[Dict[str, Any]] = []
    all_fix_rotations: Dict[int, int] = {}
    for idx in range(num_chunks):
        with open(chunk_path(idx), "r", encoding="utf-8") as f:
            data = json.load(f)
        start_p = int(data.get("start_page", 0))
        all_per_page_md.extend(data.get("per_page_md", []))
        for hm in (data.get("headings_meta") or []):
            entry = dict(hm)
            entry["page_num"] = start_p + int(entry.get("page_offset", 0)) + 1
            all_headings_meta.append(entry)
        for local_k, deg in (data.get("page_rotations") or {}).items():
            try:
                all_fix_rotations[start_p + int(local_k)] = int(deg)
            except Exception:
                pass

    if missing and all_fix_rotations:
        # Detect 180°-inverted 2-page spreads so left/right halves are swapped back to true reading order
        spread_pairs: List[Tuple[int, int]] = []
        try:
            meta_doc = pymupdf.open(split_pdf_path)
            kw = (meta_doc.metadata or {}).get("keywords") or ""
            meta_doc.close()
            if "spread_pairs=" in kw:
                raw_json = kw.split("spread_pairs=", 1)[1].strip()
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    spread_pairs = [(int(pair[0]), int(pair[1])) for pair in parsed if len(pair) == 2]
        except Exception:
            spread_pairs = []

        if not spread_pairs:
            # Fallback for older split PDFs without spread_pairs metadata: greedy adjacent 180° pairs
            rot180 = sorted(p for p, deg in all_fix_rotations.items() if deg == 180)
            i = 0
            while i + 1 < len(rot180):
                if rot180[i + 1] == rot180[i] + 1:
                    spread_pairs.append((rot180[i], rot180[i + 1]))
                    i += 2
                else:
                    i += 1

        swap_pairs = [
            (a, b)
            for a, b in spread_pairs
            if all_fix_rotations.get(a) == 180 and all_fix_rotations.get(b) == 180
        ]
        for a, b in swap_pairs:
            if 0 <= a < len(all_per_page_md) and 0 <= b < len(all_per_page_md):
                all_per_page_md[a], all_per_page_md[b] = all_per_page_md[b], all_per_page_md[a]
            for hm in all_headings_meta:
                if hm.get("page_num") == a + 1:
                    hm["page_num"] = b + 1
                elif hm.get("page_num") == b + 1:
                    hm["page_num"] = a + 1

        if progress_cb:
            progress_cb({
                "stage": "ocr",
                "percent": 80.5,
                "done": total_pages,
                "total": total_pages,
                "speed": 0.0,
                "message": f"회전 페이지 {len(all_fix_rotations)}장 정방향 교정 중"
                + (f" (양면 {len(swap_pairs)}쌍 좌우 순서 교정)" if swap_pairs else "")
                + "...",
            })
        _apply_page_rotations_to_pdf(
            split_pdf_path, all_fix_rotations, scan_mode=scan_mode, swap_pairs=swap_pairs
        )

    return all_per_page_md, all_headings_meta


# ---------------------------------------------------------------------------
# Printed TOC Auto-Detection, OCR Normalization & Monotonic Body Matching
# ---------------------------------------------------------------------------
_TOC_HEADER_LINE_RE = re.compile(
    r"^(?:#{1,3}\s*)?(?:차\s*례|목\s*차|Contents|Table\s+of\s+Contents)\s*$",
    re.IGNORECASE,
)


def _strip_viewer_footers_text(text: str) -> str:
    if not text:
        return ""
    cleaned_lines: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if s and _VIEWER_FOOTER_RE.match(s):
            continue
        cleaned_lines.append(_VIEWER_FOOTER_INLINE_RE.sub("", ln).rstrip())
    return "\n".join(cleaned_lines).strip()


def _char_bigrams(s: str) -> set:
    k = _norm_title_key(s)
    if len(k) < 2:
        return {k} if k else set()
    return {k[i : i + 2] for i in range(len(k) - 1)}


def _title_similarity(needle: str, haystack: str) -> float:
    nk = _norm_title_key(needle)
    hk = _norm_title_key(haystack)
    if not nk or not hk:
        return 0.0
    if nk == hk:
        return 1.0
    if nk in hk:
        return 0.94
    nb = _char_bigrams(nk)
    hb = _char_bigrams(hk)
    if not nb or not hb:
        return 0.0
    return len(nb & hb) / float(len(nb))


def _strip_toc_prefix(title: str) -> str:
    """Extract core title without leading part/chapter/number prefix for fuzzy body matching."""
    t = re.sub(r"^\s*(?:제\s*)?\d+\s*[부편권장절]\s*[.:|\-]\s*", "", title).strip()
    t = re.sub(r"^\s*(?:I{1,3}|IV|V|VI{0,3})[A-F]\s*[.|:\-]\s*", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"^\s*부록\s*\d*\s*[:.|\-]\s*", "", t).strip()
    t = re.sub(r"^\s*\d+\s*[.|:\-]\s*", "", t).strip()
    return t or title.strip()


def _detect_printed_toc_pages(per_page_md: List[str]) -> Tuple[List[int], str]:
    """Detect printed TOC page(s) (e.g., 차례 / 목차 / Contents) in the front matter of a book."""
    scan_limit = min(len(per_page_md), max(14, min(30, len(per_page_md) // 5)))
    toc_pages: List[int] = []

    for i in range(scan_limit):
        raw = _strip_viewer_footers_text(per_page_md[i] or "")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if not lines:
            continue
        is_toc_start = any(_TOC_HEADER_LINE_RE.match(ln) for ln in lines[:4])
        if not is_toc_start:
            continue

        toc_pages.append(i + 1)
        # Include immediately following continuation pages while TOC-like markers remain dense
        for j in range(i + 1, min(i + 4, len(per_page_md))):
            nxt_raw = _strip_viewer_footers_text(per_page_md[j] or "")
            if not nxt_raw:
                continue
            period_cnt = len(re.findall(r"(?:다|요|니다)\.", nxt_raw))
            toc_marker_cnt = len(
                re.findall(
                    r"(?:\||부록\s*\d|(?:I{1,3}|IV|V)[A-F]\s*\||(?:10|[1-9])\s*\||서론|결론|부\.\s*우리가|\b[A-F]\s*\|)",
                    nxt_raw,
                )
            )
            if toc_marker_cnt >= 2 and period_cnt <= 2:
                toc_pages.append(j + 1)
            else:
                break
        break

    toc_text = "\n".join(_strip_viewer_footers_text(per_page_md[p - 1]) for p in toc_pages).strip()
    return toc_pages, toc_text


def _space_toc_title_if_needed(title: str, kiwi=None) -> str:
    """Restore clean Korean word spacing inside printed TOC titles squashed by OCR."""
    if not title or kiwi is None:
        return title
    hangul_len = len(re.findall(r"[가-힣]", title))
    space_cnt = title.count(" ")
    if hangul_len >= 8 and space_cnt < hangul_len / 6.0:
        try:
            # Preserve prefix (e.g. "1. ", "IIA. ", "부록 1: ")
            m = re.match(r"^((?:제\s*)?\d+\s*부\.|\d+\.|(?:I{1,3}|IV|V)[A-F]\.|부록\s*\d+:)\s*(.+)$", title)
            if m:
                prefix, body = m.group(1), m.group(2)
                spaced = kiwi.space(body.replace(":", ": "), reset_whitespace=False)
                spaced = re.sub(r"\s*:\s*", ": ", spaced).strip()
                return f"{prefix} {spaced}"
            spaced = kiwi.space(title.replace(":", ": "), reset_whitespace=False)
            return re.sub(r"\s*:\s*", ": ", spaced).strip()
        except Exception:
            pass
    return title


def _parse_printed_toc_items(toc_raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse dense OCR'd Korean TOC text (e.g. pages 9-10 of 케이프타운 서약) into clean ordered entries
    with OCR artifact fixes (pipes, broken Roman prefixes like IB/E -> IIB/IIE, 1|..10|, 부록 1..3).
    """
    if not toc_raw_text:
        return []

    kiwi = None
    try:
        from kiwipiepy import Kiwi
        kiwi = Kiwi()
    except Exception:
        kiwi = None

    text = toc_raw_text
    text = re.sub(r"^#{1,3}\s*", "", text, flags=re.MULTILINE)
    text = _strip_viewer_footers_text(text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # Fix common OCR typos in Korean printed TOCs
    text = re.sub(r"검손", "겸손", text)

    # Remove leading header word "차례" / "목차"
    text = re.sub(r"^(?:차\s*례|목\s*차|Contents|Table\s+of\s+Contents)\s+", "", text, flags=re.IGNORECASE).strip()

    # Insert clear entry boundaries before structural markers
    boundary_patterns = [
        r"(?=(?:^|\s)(?:머리말|서문|서론|결론|맺는말|에필로그|추천의\s*글|추천사|프롤로그)(?=\s|$))",
        r"(?=(?:^|\s)(?:제\s*)?\d+\s*부\.)",
        r"(?=(?:^|\s)부\.\s*\S)",
        r"(?=(?:^|\s)(?:10|[1-9])\s*\|\s*)",
        r"(?=(?:^|\s)(?:I{1,3}|IV|V)[A-F]\s*\|)",
        r"(?=(?:^|\s)(?:IB|IC|ID|IE|IF|E)\s*\|)",
        r"(?=(?:^|\s)부록(?:\s*\d+\s*:|\s+부록|\s*$))",
        r"(?=(?:^|\s)부록\s*\d+\s*:)",
    ]
    for pat in boundary_patterns:
        text = re.sub(pat, "\n", text)

    raw_chunks = [c.strip(" .") for c in text.splitlines() if c.strip()]

    items: List[Dict[str, Any]] = []
    seen_part_count = 0
    in_part2 = False
    in_appendix = False
    last_roman_prefix = ""

    for chunk in raw_chunks:
        c = re.sub(r"\s+", " ", chunk).strip()
        if not c or _TOC_HEADER_LINE_RE.match(c):
            continue
        c = re.sub(r"\s+\d{1,4}$", "", c).strip()
        c = re.sub(r"\s*\|\s*", ". ", c)

        if c == "부록":
            in_appendix = True
            items.append({"level": 1, "title": "부록", "raw": chunk, "is_group": True})
            continue

        if re.match(r"^(?:제\s*)?1\s*부\.", c):
            seen_part_count = 1
            in_part2 = False
            in_appendix = False
            title = re.sub(r"^(?:제\s*)?1\s*부\.\s*", "1부. ", c)
            items.append({"level": 1, "title": _space_toc_title_if_needed(title, kiwi), "raw": chunk})
            continue
        if re.match(r"^(?:제\s*)?2\s*부\.", c) or (seen_part_count >= 1 and re.match(r"^부\.\s*", c)):
            seen_part_count = 2
            in_part2 = True
            in_appendix = False
            last_roman_prefix = "II"
            title = re.sub(r"^(?:(?:제\s*)?2\s*)?부\.\s*", "2부. ", c)
            items.append({"level": 1, "title": _space_toc_title_if_needed(title, kiwi), "raw": chunk})
            continue

        m_app = re.match(r"^부록\s*(\d+)\s*[:.\-]\s*(.+)$", c)
        if m_app:
            in_appendix = True
            num = m_app.group(1)
            rest = m_app.group(2).strip()
            title = f"부록 {num}: {rest}"
            items.append({
                "level": 2 if any(x.get("title") == "부록" for x in items) else 1,
                "title": _space_toc_title_if_needed(title, kiwi),
                "raw": chunk,
            })
            continue

        m_rom = re.match(r"^(I{1,3}|IV|V)?([A-F])\.\s*(.+)$", c)
        if m_rom and (m_rom.group(1) or in_part2):
            prefix = m_rom.group(1) or last_roman_prefix or "II"
            if len(prefix) == 1 and last_roman_prefix == "II":
                prefix = "II"
            letter = m_rom.group(2)
            rest = m_rom.group(3).strip()
            last_roman_prefix = prefix
            title = f"{prefix}{letter}. {rest}"
            items.append({"level": 2, "title": _space_toc_title_if_needed(title, kiwi), "raw": chunk})
            continue

        m_num = re.match(r"^(\d{1,2})\.\s*(.+)$", c)
        if m_num and not in_appendix:
            n = int(m_num.group(1))
            rest = m_num.group(2).strip()
            lvl = 2 if seen_part_count >= 1 else 1
            title = f"{n}. {rest}"
            items.append({"level": lvl, "title": _space_toc_title_if_needed(title, kiwi), "raw": chunk})
            continue

        if _FRONT_BACK_MATTER_RE.match(c) or c in ("서론", "결론", "머리말", "서문", "추천의 글"):
            lvl = 2 if (c == "서론" and in_part2) else 1
            if c == "결론":
                in_part2 = False
            items.append({"level": lvl, "title": c, "raw": chunk})
            continue

        if len(c) >= 2 and len(c) <= 70:
            lvl = 2 if (seen_part_count >= 1 or in_part2 or in_appendix) else 1
            items.append({"level": lvl, "title": _space_toc_title_if_needed(c, kiwi), "raw": chunk})

    if kiwi is not None:
        del kiwi

    cleaned: List[Dict[str, Any]] = []
    for it in items:
        t = re.sub(r"\s+", " ", it["title"]).strip()
        if not t or (cleaned and _norm_title_key(cleaned[-1]["title"]) == _norm_title_key(t)):
            continue
        cleaned.append({"level": it["level"], "title": t, "is_group": bool(it.get("is_group"))})
    return cleaned


def _extract_prefix_token(title: str) -> Optional[str]:
    """Return distinctive leading marker (e.g. '1', '10', 'IIA', '부록1') for exact matching."""
    t = title.strip()
    m = re.match(r"^부록\s*(\d+)", t)
    if m:
        return f"부록{m.group(1)}"
    m = re.match(r"^(I{1,3}|IV|V)([A-F])\b", t)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    m = re.match(r"^(\d{1,2})\.\s+", t)
    if m:
        return m.group(1)
    return None


def _find_best_page_for_toc_item(
    title: str,
    per_page_md: List[str],
    start_page: int,
    max_jump: Optional[int] = None,
) -> Tuple[Optional[int], float, float]:
    """
    Locate a printed TOC entry on body pages strictly >= start_page.
    Enforces exact prefix matching when present and strong normalized similarity so
    body mentions or neighboring chapters never steal a match.
    """
    total = len(per_page_md)
    if start_page > total:
        return None, 0.0, 0.0

    end_page = min(total, start_page + max_jump) if max_jump else total
    core = _strip_toc_prefix(title)
    core_k = _norm_title_key(core)
    short_title = len(core_k) <= 3
    prefix_tok = _extract_prefix_token(title)

    best_page = None
    best_score = -1.0
    best_y = 0.0

    for pnum in range(start_page, end_page + 1):
        raw = _strip_viewer_footers_text(per_page_md[pnum - 1] or "")
        if not raw:
            continue
        raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if not raw_lines:
            continue

        top_n = min(6, len(raw_lines))
        page_best = 0.0
        page_y = 0.5
        for li in range(top_n):
            raw_ln = raw_lines[li]
            is_md_head = raw_ln.startswith("#")
            clean_ln = re.sub(r"^#{1,3}\s*", "", raw_ln).strip()
            cands = [(clean_ln, is_md_head)]
            if li + 1 < len(raw_lines):
                nxt_raw = raw_lines[li + 1]
                nxt_clean = re.sub(r"^#{1,3}\s*", "", nxt_raw).strip()
                if len(clean_ln) + len(nxt_clean) <= len(title) + 22:
                    cands.append((clean_ln + " " + nxt_clean, is_md_head or nxt_raw.startswith("#")))

            for cand, head_flag in cands:
                # Reject overly long prose paragraphs when checking titles
                if not short_title and len(cand) > len(title) + 26:
                    continue
                cand_k = _norm_title_key(cand)
                if short_title:
                    if cand_k == core_k or (len(cand_k) <= len(core_k) + 2 and core_k in cand_k):
                        sim = 1.0
                    else:
                        continue
                else:
                    sim_core = _title_similarity(core, cand)
                    if sim_core < 0.80:
                        continue
                    sim = sim_core

                    # If the TOC title has a distinctive prefix (e.g. '3.', '5.', 'IIA.', '부록 2'),
                    # reward exact prefix match strongly and penalize prefix-less prose mentions!
                    if prefix_tok is not None:
                        if prefix_tok.startswith("부록"):
                            num = prefix_tok[2:]
                            has_pfx = bool(re.match(rf"^부록\s*{num}\b", cand))
                        elif re.match(r"^[IV]+[A-F]$", prefix_tok):
                            has_pfx = bool(re.match(rf"^{prefix_tok}\b", cand, re.IGNORECASE))
                        else:
                            has_pfx = bool(re.match(rf"^{prefix_tok}(?:[\s.|:\-]|(?=[가-힣]))", cand))
                        if has_pfx:
                            sim += 0.25
                        elif not head_flag:
                            sim -= 0.18

                pos_bonus = 0.16 if li == 0 else (0.10 if li <= 2 else 0.03)
                head_bonus = 0.10 if head_flag else 0.0
                score = sim + pos_bonus + head_bonus
                if score > page_best:
                    page_best = score
                    page_y = round(min(0.95, 0.08 + li * 0.08), 3)

        min_accept = 0.95 if short_title else 0.92
        if page_best >= min_accept:
            jump_pen = 0.0012 * (pnum - start_page)
            adj = page_best - jump_pen
            if adj > best_score:
                best_score = adj
                best_page = pnum
                best_y = page_y
                # Exact top-of-page heading with prefix match -> lock in immediately
                if page_best >= 1.25:
                    break

    return best_page, best_y, best_score


def _match_printed_toc_to_body(
    toc_items: List[Dict[str, Any]],
    per_page_md: List[str],
    toc_page_nums: List[int],
) -> List[Dict[str, Any]]:
    """
    Build authoritative hierarchical TOC from printed TOC + pre-TOC front matter + back matter.
    Strictly skips printed TOC pages themselves and enforces strictly advancing body page order.
    """
    body_start = (max(toc_page_nums) + 1) if toc_page_nums else 1
    toc_page_set = set(toc_page_nums)
    result: List[Dict[str, Any]] = []

    first_toc_p = min(toc_page_nums) if toc_page_nums else 1
    for pnum in range(2, first_toc_p):
        raw = _strip_viewer_footers_text(per_page_md[pnum - 1] or "")
        for ln in raw.splitlines()[:3]:
            m = re.match(r"^(#{1,3})\s+(.+?)\s*$", ln.strip())
            if m:
                t = re.sub(r"[*_`]+", "", m.group(2)).strip()
                if _is_probable_heading(t) and t not in ("차례", "목차"):
                    result.append({
                        "id": len(result),
                        "level": 1,
                        "title": t,
                        "page_num": pnum,
                        "line_h_ratio": 0.05,
                        "y_ratio": 0.1,
                        "source": "front_matter",
                    })
                    break

    cursor = body_start
    pending_group: Optional[Dict[str, Any]] = None
    for idx, item in enumerate(toc_items):
        if item.get("is_group"):
            pending_group = item
            continue

        core_k = _norm_title_key(_strip_toc_prefix(item["title"]))
        max_jump = 35 if len(core_k) <= 3 else (95 if idx < len(toc_items) - 3 else None)
        pnum, y_ratio, score = _find_best_page_for_toc_item(item["title"], per_page_md, cursor, max_jump=max_jump)
        if pnum is None and max_jump is not None:
            pnum, y_ratio, score = _find_best_page_for_toc_item(item["title"], per_page_md, cursor, max_jump=None)

        if pnum is not None and pnum not in toc_page_set:
            if pending_group is not None:
                grp_p, _, _ = _find_best_page_for_toc_item(pending_group["title"], per_page_md, max(body_start, cursor), max_jump=max(1, pnum - cursor))
                result.append({
                    "id": len(result),
                    "level": 1,
                    "title": pending_group["title"],
                    "page_num": grp_p if grp_p is not None else pnum,
                    "line_h_ratio": 0.05,
                    "y_ratio": 0.08,
                    "source": "printed_toc",
                })
                pending_group = None
            result.append({
                "id": len(result),
                "level": int(item["level"]),
                "title": item["title"],
                "page_num": pnum,
                "line_h_ratio": 0.05 if int(item["level"]) == 1 else 0.042,
                "y_ratio": y_ratio,
                "source": "printed_toc",
            })
            # Advance cursor past matched page so subsequent appendix/items don't collide on an overview page
            cursor = pnum + 1

    if cursor <= len(per_page_md):
        tail_start = max(cursor, len(per_page_md) - 12)
        for pnum in range(tail_start, len(per_page_md) + 1):
            raw = _strip_viewer_footers_text(per_page_md[pnum - 1] or "")
            for ln in raw.splitlines()[:2]:
                clean_ln = re.sub(r"^#{1,3}\s*", "", ln).strip()
                if re.match(r"^(?:역자\s*소개|저자\s*소개|전자책\s*정보|판권|감수자\s*소개|옮긴이\s*소개)", clean_ln):
                    if not any(_norm_title_key(r["title"]) == _norm_title_key(clean_ln) for r in result):
                        result.append({
                            "id": len(result),
                            "level": 1 if "소개" in clean_ln else 2,
                            "title": clean_ln,
                            "page_num": pnum,
                            "line_h_ratio": 0.045,
                            "y_ratio": 0.1,
                            "source": "back_matter",
                        })

    if result:
        norm_lvls = _enforce_toc_tree([r["level"] for r in result])
        for i, (r, lv) in enumerate(zip(result, norm_lvls)):
            r["id"] = i
            r["level"] = lv
    return result


# ---------------------------------------------------------------------------
# Stage 3: 2-Stage Heading Hierarchy + Optional Gemini Review + kiwipiepy
# ---------------------------------------------------------------------------
_PART_LEVEL_RE = re.compile(
    r"^(?:제\s*\d+\s*[부편권](?:[\s.\-:]|$)|Part\s+[IVX\d]+(?:[\s.\-:]|$)|(?:I{1,3}|IV|VI{0,3}|IX|X)[A-Z](?=[\s.\-:]|$)|(?:I{1,3}|IV|V|VI{0,3}|IX|X)\.\s+)",
    re.IGNORECASE,
)
_ROMAN_SHORT_EXCLUDE_RE = re.compile(r"^(?:IN|IS|IF|IT|IP|IO|IX|VS|VI)\b")
_FRONT_BACK_MATTER_RE = re.compile(
    r"^(?:서문|서론|머리말|들어가는\s*말|추천사|프롤로그|결론|맺는말|에필로그|부록|참고문헌|감사의\s*글|주석|찾아보기|목차)(?:[\s.\-:]|$)"
)
_CHAPTER_LEVEL_RE = re.compile(
    r"^(?:제\s*\d+\s*장|Chapter\s+\d+|\d+\s*장)(?:[\s.\-:]|$)",
    re.IGNORECASE,
)
_DECIMAL_3_RE = re.compile(r"^\d+\.\d+\.\d+(?:[\s.\-:]|$)")
_DECIMAL_2_RE = re.compile(r"^\d+\.\d+(?:[\s.\-:]|$)")
_SUBITEM_3_RE = re.compile(r"^(?:\(\d+\)|[①-⑳]|[a-z]\)|[ㄱ-ㅎ]\.)\s*")
_NUMBERED_SUB_RE = re.compile(r"^(?:\d+[\.\)]|[A-Z]\.|[가-하]\.|제\s*\d+\s*절)\s+")


def _is_part_heading(title: str) -> bool:
    t = title.strip()
    if _ROMAN_SHORT_EXCLUDE_RE.match(t) and not re.match(r"^(?:VI)\.\s+", t):
        return False
    if re.match(r"^(?:I{1,3}|IV|VI{0,3}|IX|X)[A-Z](?:[\s.\-:]|$)", t):
        return True
    return bool(_PART_LEVEL_RE.match(t))


def _enforce_toc_tree(levels: List[int]) -> List[int]:
    out: List[int] = []
    prev_level = 0
    for raw_lvl in levels:
        lvl = max(1, min(3, int(raw_lvl)))
        if not out:
            lvl = 1
        elif lvl > prev_level + 1:
            lvl = prev_level + 1
        out.append(lvl)
        prev_level = lvl
    return out


def _norm_title_key(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _collect_heading_entries(
    per_page_md: List[str],
    headings_meta: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    heading_re = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
    meta_by_page: Dict[int, List[Dict[str, Any]]] = {}
    for hm in (headings_meta or []):
        pnum = int(hm.get("page_num", 0))
        if pnum > 0:
            meta_by_page.setdefault(pnum, []).append(hm)

    entries: List[Dict[str, Any]] = []
    for page_idx, page_text in enumerate(per_page_md):
        page_num = page_idx + 1
        candidates = meta_by_page.get(page_num, [])
        used_idx = set()

        for line in page_text.splitlines():
            m = heading_re.match(line.strip())
            if not m:
                continue
            md_level = len(m.group(1))
            title = re.sub(r"[*_`]+", "", m.group(2)).strip()
            if not _is_probable_heading(title):
                continue

            tkey = _norm_title_key(title)
            matched = None
            for ci, cand in enumerate(candidates):
                if ci in used_idx:
                    continue
                ckey = _norm_title_key(cand.get("title", ""))
                if ckey and (ckey == tkey or ckey in tkey or tkey in ckey):
                    matched = cand
                    used_idx.add(ci)
                    break

            entries.append({
                "id": len(entries),
                "title": title,
                "md_level": md_level,
                "page_num": page_num,
                "line_h_ratio": float(matched.get("line_h_ratio", 0.0)) if matched else 0.0,
                "y_ratio": float(matched.get("y_ratio", 0.5)) if matched else 0.5,
            })

    return entries


def _assign_visual_heading_levels(entries: List[Dict[str, Any]]) -> List[int]:
    if not entries:
        return []

    has_part_level = any(_is_part_heading(e["title"]) for e in entries)
    valid_heights = sorted(e["line_h_ratio"] for e in entries if e.get("line_h_ratio", 0.0) > 0.0)
    use_visual = len(valid_heights) >= 3

    l1_thresh = None
    l2_thresh = None
    med_h = None
    if use_visual:
        med_h = valid_heights[len(valid_heights) // 2]
        spread = (valid_heights[-1] - valid_heights[0]) / max(1e-5, valid_heights[0])
        if spread >= 0.18:
            q70 = valid_heights[int(len(valid_heights) * 0.70)]
            q30 = valid_heights[int(len(valid_heights) * 0.30)]
            l1_thresh = max(q70, med_h * 1.18)
            l2_thresh = min(q30, med_h * 0.90) if len(valid_heights) >= 8 else 0.0
        else:
            use_visual = False

    raw_levels: List[int] = []
    for e in entries:
        t = e["title"].strip()
        md_lvl = int(e.get("md_level", 2))
        lh = float(e.get("line_h_ratio", 0.0))
        yr = float(e.get("y_ratio", 0.5))

        if _is_part_heading(t) or _FRONT_BACK_MATTER_RE.match(t):
            lvl = 1
        elif _CHAPTER_LEVEL_RE.match(t):
            lvl = 2 if has_part_level else 1
        elif _DECIMAL_3_RE.match(t) or _SUBITEM_3_RE.match(t):
            lvl = 3
        elif _DECIMAL_2_RE.match(t):
            lvl = 3 if has_part_level else 2
        elif _NUMBERED_SUB_RE.match(t):
            lvl = 2
        elif use_visual and lh > 0.0:
            if l1_thresh is not None and lh >= l1_thresh:
                lvl = 1
            elif med_h is not None and yr < 0.22 and lh >= med_h * 1.05 and len(t) <= 32:
                lvl = 1
            elif l2_thresh and lh < l2_thresh:
                lvl = 3
            else:
                lvl = 2
        else:
            lvl = 2 if has_part_level else (1 if md_lvl <= 1 else 2)

        raw_levels.append(lvl)

    return _enforce_toc_tree(raw_levels)


def _extract_json_array(text: str) -> Optional[list]:
    if not text:
        return None
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, list) else None
    except Exception:
        return None


_SUBHEADING_INDEX_RE = re.compile(
    r"^\s*(?:제\s*\d+\s*[부편권장절]|Part\s+[IVX\d]+|Chapter\s+\d+|(?:I{1,3}|IV|V|VI{0,3})[A-F]\b|부록\s*\d|\d{1,2}\.\s*\S|[A-G]\.\s+\S)",
    re.IGNORECASE,
)


def _build_page_start_index(per_page_md: List[str]) -> str:
    """
    Compact page index with opening snippet + detected mid-page subheadings so Gemini (Shift+Alt+G)
    can map L1, L2, AND L3 subheadings to exact PDF page numbers.
    """
    if not per_page_md:
        return ""
    n = len(per_page_md)
    max_chars = 42 if n <= 300 else (34 if n <= 500 else 24)
    lines: List[str] = []
    for i, page_md in enumerate(per_page_md):
        clean_raw = _strip_viewer_footers_text(page_md or "")
        raw_lines = [re.sub(r"^#{1,3}\s*", "", ln).strip() for ln in clean_raw.splitlines()]
        raw_lines = [ln for ln in raw_lines if ln]
        if not raw_lines:
            continue
        flat = re.sub(r"\s+", " ", " ".join(raw_lines)).strip()
        snippet = flat[:max_chars]

        # Collect short mid-page subheading candidates (L2/L3 clues)
        subs: List[str] = []
        for ln in raw_lines[1:]:
            if len(ln) <= 55 and _SUBHEADING_INDEX_RE.match(ln) and _is_probable_heading(ln):
                if _norm_title_key(ln)[:10] not in _norm_title_key(snippet):
                    subs.append(ln[:36])
            if len(subs) >= 2:
                break

        entry = f"p.{i + 1}: {snippet}"
        if subs:
            entry += " | 소제목: " + " / ".join(subs)
        lines.append(entry)
    return "\n".join(lines)


def _parse_rich_toc_array(parsed: list, total_pages: int) -> Optional[List[Dict[str, Any]]]:
    """Parse Gemini rich authoritative TOC array: [{"level": 1, "title": "...", "page": 26}, ...]."""
    if not parsed:
        return None
    sample_rich = any(
        isinstance(it, dict) and "title" in it and ("page" in it or "page_num" in it)
        for it in parsed
    )
    if not sample_rich:
        return None

    out: List[Dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
        if not title:
            continue
        try:
            lv = int(item.get("level", 1))
        except Exception:
            lv = 1
        if lv <= 0:
            continue
        raw_p = item.get("page", item.get("page_num", 1))
        try:
            pnum = int(raw_p)
        except Exception:
            continue
        if total_pages > 0:
            pnum = max(1, min(total_pages, pnum))
        out.append({
            "id": len(out),
            "level": max(1, min(3, lv)),
            "title": title[:120],
            "page_num": pnum,
            "line_h_ratio": 0.05 if lv == 1 else (0.042 if lv == 2 else 0.036),
            "y_ratio": 0.1,
            "source": "gemini",
        })

    if not out:
        return None
    norm_lvls = _enforce_toc_tree([e["level"] for e in out])
    for i, (e, lv) in enumerate(zip(out, norm_lvls)):
        e["id"] = i
        e["level"] = lv
    return out


def _call_gemini_generate(
    prompt: str,
    api_key: str,
    model: str = "gemini-2.5-flash",
    use_google_search: bool = True,
    timeout: int = 90,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload: Dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }
    if use_google_search:
        # Note: Do not set responseMimeType='application/json' together with google_search tool
        payload["tools"] = [{"google_search": {}}]
    else:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()


def review_toc_with_gemini(
    entries: List[Dict[str, Any]],
    stage1_levels: List[int],
    api_key: str = "",
    model: str = "gemini-2.5-flash",
    book_name: str = "",
    printed_toc_pages: Optional[List[int]] = None,
    printed_toc_text: str = "",
    per_page_md: Optional[List[str]] = None,
) -> Tuple[List[int], Optional[List[Dict[str, Any]]]]:
    """
    Call Gemini (with Google Search grounding enabled!) using the book title, printed TOC pages,
    auto-matched entries, and compact per-page start index to produce a clean authoritative TOC.
    Returns (final_levels, rich_structured_toc or None).
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return stage1_levels, None

    print(f"🧠 Gemini + Google 검색으로 목차 구조 분석 중 ({model}, 책: {book_name or '미상'})...")
    prompt = _build_manual_toc_prompt(
        entries,
        stage1_levels,
        book_name=book_name,
        printed_toc_pages=printed_toc_pages,
        printed_toc_text=printed_toc_text,
        per_page_md=per_page_md,
    )
    total_pages = len(per_page_md) if per_page_md else max((int(e.get("page_num", 1)) for e in entries), default=1)

    out_text = ""
    for use_search in (True, False):
        try:
            out_text = _call_gemini_generate(prompt, key, model=model, use_google_search=use_search, timeout=90)
            if out_text:
                break
        except Exception as exc:
            label = "Google 검색 연동" if use_search else "기본 JSON"
            print(f"⚠️ Gemini {label} 호출 실패: {exc}")

    if not out_text:
        return stage1_levels, None

    parsed = _extract_json_array(out_text)
    if not parsed:
        print("⚠️ Gemini 응답에서 JSON 배열을 추출하지 못했습니다 → 1차 자동 결과 유지")
        return stage1_levels, None

    rich = _parse_rich_toc_array(parsed, total_pages=total_pages)
    if rich:
        print(f"✅ Gemini 목차 완성: 총 {len(rich)}개 정식 목차 항목 (오탈자 교정 + 페이지 매칭)")
        return [e["level"] for e in rich], rich

    # Legacy ID-based fallback
    updated = list(stage1_levels)
    valid_ids = {int(e["id"]): i for i, e in enumerate(entries)}
    for item in parsed:
        if isinstance(item, dict) and "id" in item and "level" in item:
            try:
                iid = int(item["id"])
                lv = int(item["level"])
                if iid in valid_ids:
                    updated[valid_ids[iid]] = 0 if lv <= 0 else max(1, min(3, lv))
            except Exception:
                pass
    result = _normalize_levels_with_drops(updated)
    print(f"✅ Gemini ID 기반 목차 검토 완료 ({len(result)}개 항목)")
    return result, None


_KO_PARTICLE_START_RE = re.compile(
    r"^(고|며|면|서|지만|는데|은데|는데도|니다|습니다|ㅂ니다|신다|한다|된다|이다|었다|았다|였다|은|는|이|가|을|를|의|에|에서|에게|로|으로|와|과|도|만|까지|부터|처럼|보다|라고|다고|다고도|이며|이고)"
)
_VIEWER_FOOTER_RE = re.compile(
    r"^\s*(?:[ⓘiI1l]?\s*\d{1,3}\s*%(?:\s*[/|·\-]\s*.{0,80}|\s*(?!(?:(?:의|가|은|는|을|를|로|와|과|도|만|에|에서|씩)(?:\s|$)|이상|이하|미만|초과|정도|가량|할인|상승|하락|증가|감소|수준|비율|확률|만큼))[^.?!]{1,60})?|\d{1,4}\s*/\s*\d{1,4})\s*$"
)
_STANDALONE_PAGENUM_RE = re.compile(r"^\s*[-·|/\[\]()\d\s]{1,10}\s*$")
_SENTENCE_END_RE = re.compile(r'[.?!…"\'”’)\]:;]\s*$')
_HANGUL_END_RE = re.compile(r"[가-힣]$")
_HANGUL_START_RE = re.compile(r"^[가-힣]")
_PURE_HANGUL_TOKEN_RE = re.compile(r"^[가-힣]+$")
_NO_MERGE_STANDALONE = {
    "그", "이", "저", "한", "두", "세", "네", "더", "덜", "잘", "못", "안", "다", "또", "곧", "꼭", "늘",
    "및", "중", "내", "외", "전", "후", "온", "새", "참", "큰", "작은", "모든", "어떤", "이런", "그런",
    "수", "것", "때", "말", "일", "곳", "바", "줄", "번", "분", "명", "개", "년", "월", "일", "쪽", "장",
}


def _repair_broken_korean_words(text: str, kiwi=None, pair_cache: Optional[Dict[Tuple[str, str], bool]] = None) -> str:
    """
    Fix justified-PDF OCR spaces injected inside Korean words (e.g. '복음 주의자들은' -> '복음주의자들은',
    '신 학적' -> '신학적', '우 리가' -> '우리가', '마 닐라' -> '마닐라', '크리 스토퍼' -> '크리스토퍼')
    and missing spaces after punctuation/periods.
    """
    if not text:
        return text

    # Polish punctuation spacing common in Korean OCR
    text = re.sub(r"([.?!…])(?=[가-힣A-Za-z0-9\"“])", r"\1 ", text)
    text = re.sub(r",(?=[가-힣A-Za-z])", ", ", text)
    text = re.sub(r"([가-힣])([\"“‘][가-힣A-Za-z0-9])", r"\1 \2", text)
    text = re.sub(r"([\"“‘])\s+", r"\1", text)
    text = re.sub(r"\s+([\"”’])", r"\1", text)
    text = re.sub(r"([가-힣][\"”’])(과|와|는|은|를|을|에|에서|의|로|으로|도|만|라고|다고|이라는|라는)", r"\1\2", text)
    text = re.sub(r" {2,}", " ", text)

    if kiwi is None:
        return text

    if pair_cache is None:
        pair_cache = {}

    tokens = text.split(" ")
    if len(tokens) < 2:
        return text

    out: List[str] = [tokens[0]]
    for nxt in tokens[1:]:
        prev = out[-1]
        # Strip trailing punctuation from nxt for pure Hangul check
        m_prev = re.match(r"^([\"“‘'(]*)([가-힣]+)$", prev)
        m_nxt = re.match(r"^([가-힣]+)([\"”’').,?!;:]*)$", nxt)
        if m_prev and m_nxt:
            a = m_prev.group(2)
            b = m_nxt.group(1)
            # Only test likely broken-word pairs (short syllable chunks or particle starts)
            if (
                len(a) <= 2
                or len(b) <= 2
                or _KO_PARTICLE_START_RE.match(b)
            ) and not (len(a) == 1 and a in _NO_MERGE_STANDALONE and len(b) >= 2 and not _KO_PARTICLE_START_RE.match(b)):
                key = (a, b)
                should_join = pair_cache.get(key)
                if should_join is None:
                    try:
                        joined = a + b
                        spaced = kiwi.space(joined, reset_whitespace=True)
                        should_join = (spaced == joined)
                    except Exception:
                        should_join = False
                    pair_cache[key] = should_join
                if should_join:
                    out[-1] = prev + nxt
                    continue
        out.append(nxt)

    return " ".join(out)


def _dedupe_consecutive_pages(per_page_md: List[str]) -> List[str]:
    """Drop accidentally double-captured overlapping pages (checks rolling window of last 4 pages)."""
    cleaned: List[str] = []
    recent_keys: List[str] = []
    for page_md in per_page_md:
        raw = _strip_viewer_footers_text(page_md or "")
        k = _norm_title_key(re.sub(r"^#{1,3}\s*", "", raw, flags=re.MULTILINE))
        is_dup = False
        if len(k) >= 70:
            for prev_k in recent_keys:
                if k == prev_k or (len(k) <= len(prev_k) * 1.1 and _title_similarity(k[:260], prev_k) >= 0.86):
                    is_dup = True
                    break
        if is_dup:
            cleaned.append("")
            continue
        cleaned.append(page_md)
        if len(k) >= 60:
            recent_keys.append(k)
            if len(recent_keys) > 4:
                recent_keys.pop(0)
    return cleaned


_DECORATIVE_BANNER_RE = re.compile(
    r"^[\sXx\*·•✿❀─—\-~|/\\_()\[\]{}<>\"'.,:;+=]*?"
    r"(?:chap[tl1if]er|chapt[ae]r|p\s*a\s*r\s*t|section|prologue|epilogue|제\s*\d+\s*[장부편]|0?\d{1,2}\.?)"
    r"[\sXx\*·•✿❀─—\-~|/\\_()\[\]{}<>\"'.,:;+=]*$",
    re.IGNORECASE,
)


def _is_decorative_heading_banner(line: str) -> bool:
    s = (line or "").strip()
    if not s or len(s) > 36:
        return False
    return bool(_DECORATIVE_BANNER_RE.match(s))


def _strip_heading_prefix_loose(text: str) -> str:
    s = _strip_toc_prefix(text or "").strip()
    s = re.sub(
        r"^(?:p\s*a\s*r\s*t|chap[tl1if]er|chapt[ae]r|section)\s*[:.\-·]?\s*",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    return s


def _inject_structured_headings_into_page(
    page_md: str,
    page_headings: List[Dict[str, Any]],
) -> str:
    """
    Strip bogus OCR '#' markers on a page while preserving blank-line paragraph breaks,
    and inject authoritative structured TOC headings at their matching lines.
    """
    raw = _strip_viewer_footers_text(page_md or "")
    lines: List[str] = []
    for ln in raw.splitlines():
        s = re.sub(r"^#{1,3}\s*", "", ln).strip() if ln.strip() else ""
        if not s:
            if lines and lines[-1] != "":
                lines.append("")
        else:
            lines.append(s)
    while lines and lines[-1] == "":
        lines.pop()

    if not page_headings:
        return "\n".join(lines)

    used_line_idx = set()
    output_lines: List[str] = []
    unmatched_headings: List[Dict[str, Any]] = []
    heading_at_line: Dict[int, List[Dict[str, Any]]] = {}

    for h in page_headings:
        core = _strip_heading_prefix_loose(h["title"])
        best_i = None
        best_consume = 1
        best_sim = 0.0
        for i in range(len(lines)):
            if i in used_line_idx or not lines[i]:
                continue
            l_loose = _strip_heading_prefix_loose(lines[i])
            sim1 = max(
                _title_similarity(h["title"], lines[i]),
                _title_similarity(core, lines[i]),
                _title_similarity(core, l_loose) if l_loose else 0.0,
            )
            # Guard: only consume lines that aren't long body paragraphs
            if sim1 > best_sim and len(lines[i]) <= len(h["title"]) + 24:
                best_sim = sim1
                best_i = i
                best_consume = 1
            if i + 1 < len(lines) and (i + 1) not in used_line_idx and lines[i + 1]:
                combo = lines[i] + " " + lines[i + 1]
                if len(combo) <= len(h["title"]) + 24:
                    c_loose = _strip_heading_prefix_loose(combo)
                    sim2 = max(
                        _title_similarity(h["title"], combo),
                        _title_similarity(core, combo),
                        _title_similarity(core, c_loose) if c_loose else 0.0,
                    )
                    if sim2 > best_sim + 0.04:
                        best_sim = sim2
                        best_i = i
                        best_consume = 2
        if best_i is not None and best_sim >= 0.65:
            heading_at_line.setdefault(best_i, []).append(h)
            for k in range(best_i, best_i + best_consume):
                used_line_idx.add(k)
            # Also drop decorative banner lines immediately above (up to 3) or 1 line below
            for k in range(max(0, best_i - 3), best_i):
                if k not in used_line_idx and lines[k] and _is_decorative_heading_banner(lines[k]):
                    used_line_idx.add(k)
            below = best_i + best_consume
            if below < len(lines) and below not in used_line_idx and lines[below] and _is_decorative_heading_banner(lines[below]):
                used_line_idx.add(below)
        else:
            unmatched_headings.append(h)

    # Prepend any heading whose OCR text was completely missing/garbled on this page
    for h in unmatched_headings:
        output_lines.append(f"{'#' * int(h['level'])} {h['title']}")
        output_lines.append("")
        core = _strip_heading_prefix_loose(h["title"])
        for k in range(min(4, len(lines))):
            if k in used_line_idx or not lines[k]:
                continue
            l_loose = _strip_heading_prefix_loose(lines[k])
            if _is_decorative_heading_banner(lines[k]) or (
                l_loose and len(lines[k]) <= 80 and _title_similarity(core, l_loose) >= 0.78
            ):
                used_line_idx.add(k)

    for i, ln in enumerate(lines):
        if i in heading_at_line:
            if output_lines and output_lines[-1] != "":
                output_lines.append("")
            for h in heading_at_line[i]:
                output_lines.append(f"{'#' * int(h['level'])} {h['title']}")
            output_lines.append("")
            continue
        if i in used_line_idx:
            continue
        if ln == "":
            if output_lines and output_lines[-1] != "":
                output_lines.append("")
            continue
        output_lines.append(ln)

    return "\n".join(output_lines)


def _join_korean_seam(prev_text: str, next_text: str, kiwi=None) -> str:
    prev_text = prev_text.rstrip()
    next_text = next_text.lstrip()
    if not prev_text:
        return next_text
    if not next_text:
        return prev_text

    if prev_text.endswith("-") and len(prev_text) >= 2 and prev_text[-2].isalpha() and next_text[0].isalpha():
        return prev_text[:-1] + next_text

    if _HANGUL_END_RE.search(prev_text) and _HANGUL_START_RE.search(next_text):
        prev_parts = prev_text.rsplit(None, 1)
        next_parts = next_text.split(None, 1)
        last_tok = prev_parts[-1]
        first_tok = next_parts[0]
        prev_head = prev_parts[0] + " " if len(prev_parts) > 1 else ""
        next_tail = " " + next_parts[1] if len(next_parts) > 1 else ""

        if kiwi is not None:
            try:
                fixed_seam = kiwi.space(last_tok + first_tok, reset_whitespace=True)
                return f"{prev_head}{fixed_seam}{next_tail}"
            except Exception:
                pass

        if _KO_PARTICLE_START_RE.match(first_tok):
            return f"{prev_text}{next_text}"
        return f"{prev_text} {next_text}"

    return f"{prev_text} {next_text}"


_CJK_HANJA_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_INLINE_HANJA_ASCII_NOISE_RE = re.compile(
    r"(?<=[가-힣])[A-Za-z](?=[가-힣])(?!(?:형|급|선|열|군|조|팀|동|호|층|관|반|석|안|측))"
)
_INLINE_SHORT_ASCII_PARTICLE_RE = re.compile(
    r"(?<=[가-힣])\s+([A-Za-z]{1,2})(?=(?:이|가|은|는|을|를|의|에|로|으로|와|과|도|만|에서|이다|이기|이라))"
)
_LEADING_SHORT_ASCII_NOISE_RE = re.compile(r"^((?:[A-Za-z]{1,2}\s+){1,2})(?=[가-힣])")
_KEEP_SHORT_ACRONYMS = {
    "AI", "IT", "PC", "TV", "OS", "UI", "UX", "IP", "ID", "OK", "VS", "CD",
    "PD", "MD", "PR", "HR", "QA", "DB", "JS", "TS", "GO", "C", "R",
    "I", "II", "III", "IV", "V", "VI",
}
_KEEP_ROMAN_NUMERALS = {"I", "II", "III", "IV", "V", "VI"}


def _clean_inline_hanja_ascii_noise(text: str) -> str:
    """Strip CJK Hanja characters (and empty parens) plus 1-2 letter Latin OCR noise from inline Hanja."""
    text = _CJK_HANJA_RE.sub("", text)
    text = _EMPTY_PARENS_RE.sub("", text)
    text = _INLINE_HANJA_ASCII_NOISE_RE.sub("", text)

    def _drop_particle_noise(m: re.Match) -> str:
        tok = m.group(1)
        if tok.upper() in _KEEP_SHORT_ACRONYMS or tok in _KEEP_SHORT_ACRONYMS:
            return m.group(0)
        return ""

    text = _INLINE_SHORT_ASCII_PARTICLE_RE.sub(_drop_particle_noise, text)

    m_lead = _LEADING_SHORT_ASCII_NOISE_RE.match(text)
    if m_lead:
        toks = m_lead.group(1).split()
        is_roman = any(t.upper() in _KEEP_ROMAN_NUMERALS for t in toks)
        is_single_acronym = len(toks) == 1 and toks[0].upper() in _KEEP_SHORT_ACRONYMS
        if not is_roman and not is_single_acronym:
            text = text[m_lead.end():]
    return text


_SCENE_BREAK_RE = re.compile(r"^[\*\u2217·•─—\-](?:\s*[\*\u2217·•─—\-]){2,}$")
_ROMAN_DIVIDER_RE = re.compile(r"^(?:I|II|III|IV|V|VI|VII|VIII|IX|X)$")
_PHOTO_HALLUCINATION_TOKEN_RE = re.compile(
    r"(?<!\w)(?=[A-Za-z0-9]*([A-Za-z])\1{2,})(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{4,}(?!\w)"
)
_STANDALONE_ICON_NOISE_RE = re.compile(r"^[A-Za-z\d\W_]{1,2}$")


def _is_structural_md_line(line: str) -> bool:
    return bool(re.match(r"^(#{1,6}\s|>\s?|[-*+]\s|\d+[.)]\s|\||!\[|```|~~~)", line.lstrip()))


def clean_korean_markdown(
    per_page_md: List[str],
    precomputed_heading_levels: Optional[List[int]] = None,
    use_kiwi: bool = True,
    structured_toc: Optional[List[Dict[str, Any]]] = None,
) -> str:
    kiwi = None
    if use_kiwi:
        try:
            from kiwipiepy import Kiwi
            kiwi = Kiwi()
            print("✨ kiwipiepy 한국어 형태소 띄어쓰기/줄바꿈 보정 실행 중...")
        except Exception as exc:
            print(f"ℹ️ kiwipiepy 미사용 (규칙 보정): {exc}")

    # 1) Deduplicate accidentally repeated screenshot pages
    pages_work = _dedupe_consecutive_pages(per_page_md)

    # 1b) Book-wide statistics: detect repeating running headers / footers (>=3 pages, <=40 chars)
    edge_counts: Dict[str, int] = {}
    for page_md in pages_work:
        if not page_md:
            continue
        non_empty = [ln.strip() for ln in page_md.splitlines() if ln.strip()]
        if not non_empty:
            continue
        candidates = {non_empty[0]}
        if len(non_empty) > 1:
            candidates.add(non_empty[-1])
        for cand in candidates:
            c_clean = re.sub(r"^#{1,3}\s*", "", cand).strip()
            if 0 < len(c_clean) <= 40:
                norm_k = _norm_title_key(c_clean)
                if norm_k:
                    edge_counts[norm_k] = edge_counts.get(norm_k, 0) + 1
    repeating_edge_keys = {k for k, cnt in edge_counts.items() if cnt >= 3}

    # 2) If authoritative structured_toc is given, strip raw OCR '#' markers and inject clean headings per page
    headings_by_page: Dict[int, List[Dict[str, Any]]] = {}
    if structured_toc is not None:
        for item in structured_toc:
            if int(item.get("level", 1)) > 0:
                pnum = int(item.get("page_num", 1))
                headings_by_page.setdefault(pnum, []).append(item)

    blocks: List[Tuple[str, str]] = []
    for p_idx, page_md in enumerate(pages_work):
        if not page_md:
            continue
        pnum = p_idx + 1
        page_headings = headings_by_page.get(pnum, [])

        # Ghost watermark page guard: <=3 non-space chars, no assigned heading, not a Roman numeral
        raw_no_ws = re.sub(r"\s+", "", _strip_viewer_footers_text(page_md))
        if not page_headings and len(raw_no_ws) <= 3 and not _ROMAN_DIVIDER_RE.match(raw_no_ws):
            continue

        if structured_toc is not None:
            page_text = _inject_structured_headings_into_page(page_md, page_headings)
        else:
            page_text = _strip_viewer_footers_text(page_md)

        # Strip repeating running header/footer on first/last non-empty lines of the page
        raw_lines = page_text.splitlines()
        non_empty_idxs = [li for li, ln in enumerate(raw_lines) if ln.strip()]
        if non_empty_idxs:
            edge_idxs = {non_empty_idxs[0], non_empty_idxs[-1]}
            for li in sorted(edge_idxs, reverse=True):
                s = raw_lines[li].strip()
                if s.startswith("#"):
                    continue
                if _VIEWER_FOOTER_RE.match(s) or _norm_title_key(s) in repeating_edge_keys:
                    raw_lines[li] = ""
        lines = raw_lines
        cur_para: List[str] = []

        def flush_para():
            if not cur_para:
                return
            merged = cur_para[0].strip()
            for nxt in cur_para[1:]:
                merged = _join_korean_seam(merged, nxt.strip(), kiwi=kiwi)
            if merged:
                blocks.append(("para", merged))
            cur_para.clear()

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                flush_para()
                continue
            if _VIEWER_FOOTER_RE.match(stripped):
                continue
            if _SCENE_BREAK_RE.match(stripped):
                flush_para()
                blocks.append(("struct", "***"))
                continue
            if _ROMAN_DIVIDER_RE.match(stripped):
                flush_para()
                blocks.append(("scene_num", stripped))
                continue
            if _PHOTO_HALLUCINATION_TOKEN_RE.fullmatch(stripped) or _STANDALONE_ICON_NOISE_RE.match(stripped):
                continue
            if _STANDALONE_PAGENUM_RE.match(stripped) and not re.match(r"^\d+[.)]\s", stripped):
                continue
            if _is_structural_md_line(raw_line):
                flush_para()
                blocks.append(("struct", stripped))
            else:
                cur_para.append(stripped)
        flush_para()

    # 3) Join sentences split across page boundaries
    merged_blocks: List[Tuple[str, str]] = []
    for kind, text in blocks:
        if (
            kind == "para"
            and merged_blocks
            and merged_blocks[-1][0] == "para"
            and not _SENTENCE_END_RE.search(merged_blocks[-1][1])
        ):
            merged_blocks[-1] = ("para", _join_korean_seam(merged_blocks[-1][1], text, kiwi=kiwi))
        else:
            merged_blocks.append((kind, text))

    # 3b) Safety net: drop decorative chapter/part OCR noise & duplicate heading echoes next to '#' headings
    cleaned_blocks: List[Tuple[str, str]] = []
    n_mb = len(merged_blocks)
    for idx_b, (kind, text) in enumerate(merged_blocks):
        if kind == "para":
            text = _PHOTO_HALLUCINATION_TOKEN_RE.sub("", text)
            text = re.sub(r"[ \t]{2,}", " ", text).strip()
            if not text or _STANDALONE_ICON_NOISE_RE.match(text):
                continue
            prev_is_h = bool(idx_b > 0 and merged_blocks[idx_b - 1][0] == "struct" and merged_blocks[idx_b - 1][1].lstrip().startswith("#"))
            next_is_h = bool(idx_b + 1 < n_mb and merged_blocks[idx_b + 1][0] == "struct" and merged_blocks[idx_b + 1][1].lstrip().startswith("#"))
            if (prev_is_h or next_is_h) and _is_decorative_heading_banner(text):
                continue
            if prev_is_h and len(text) <= 80:
                prev_title = re.sub(r"^#{1,6}\s*", "", merged_blocks[idx_b - 1][1].strip())
                p_core = _strip_heading_prefix_loose(prev_title)
                t_core = _strip_heading_prefix_loose(text)
                if p_core and t_core and _title_similarity(p_core, t_core) >= 0.78:
                    continue
        cleaned_blocks.append((kind, text))
    merged_blocks = cleaned_blocks

    # 4) Legacy ID-based heading level override (only when structured_toc wasn't used)
    if structured_toc is None:
        heading_line_re = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
        h_indices = []
        h_titles = []
        for i, (kind, text) in enumerate(merged_blocks):
            if kind != "struct":
                continue
            mh = heading_line_re.match(text.strip())
            if mh:
                t = re.sub(r"[*_`]+", "", mh.group(2)).strip()
                if _is_probable_heading(t):
                    h_indices.append(i)
                    h_titles.append(t)
                else:
                    merged_blocks[i] = ("para", t)

        if precomputed_heading_levels and len(precomputed_heading_levels) == len(h_indices):
            kept_levels: List[int] = []
            kept_pos: List[int] = []
            for idx_b, raw_lv, title in zip(h_indices, precomputed_heading_levels, h_titles):
                if int(raw_lv) <= 0:
                    merged_blocks[idx_b] = ("para", title)
                else:
                    kept_pos.append(idx_b)
                    kept_levels.append(int(raw_lv))
            norm_lvls = _enforce_toc_tree(kept_levels)
            for idx_b, lv in zip(kept_pos, norm_lvls):
                title = h_titles[h_indices.index(idx_b)]
                merged_blocks[idx_b] = ("struct", f"{'#' * lv} {title}")

    # 5) Fast cached broken-word repair + final spacing polish
    pair_cache: Dict[Tuple[str, str], bool] = {}
    final_parts: List[str] = []
    for kind, text in merged_blocks:
        if kind == "para":
            text = _repair_broken_korean_words(text, kiwi=kiwi, pair_cache=pair_cache)
            text = _clean_inline_hanja_ascii_noise(text)
            if kiwi is not None:
                try:
                    text = kiwi.space(text, reset_whitespace=False)
                except Exception:
                    pass
        final_parts.append(text)

    if kiwi is not None:
        del kiwi
        gc.collect()

    return "\n\n".join(p for p in final_parts if p.strip()).strip()


# ---------------------------------------------------------------------------
# Stage 4: Structured PDF (Bookmarks Only) & Multi-Device EPUB3
# ---------------------------------------------------------------------------
def build_structured_pdf(
    split_pdf_path: str,
    toc: List[List],
    output_pdf_path: str,
    book_title: str = "Structured Book",
) -> str:
    print("3/4 구조화 PDF (단면 + 계층 북마크, 삼성노트/Drive 자동 OCR 호환) 생성 중...")
    doc = pymupdf.open(split_pdf_path)
    doc.set_metadata({"title": book_title, "creator": "Local Parallel OCR Pipeline"})
    if toc:
        doc.set_toc(toc)
    doc.save(output_pdf_path, garbage=4, deflate=True)
    doc.close()
    pymupdf.TOOLS.store_shrink(100)
    gc.collect()
    print(f"✅ 구조화 PDF 완료: {output_pdf_path} (북마크 {len(toc)}개)")
    return output_pdf_path


def _optimize_cover_jpeg(pil_img: Image.Image, max_w: int = 1200, max_h: int = 1600, quality: int = 85) -> Tuple[bytes, int, int]:
    img = pil_img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_w / float(w), max_h / float(h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), img.width, img.height


def build_epub_from_markdown(
    clean_md: str,
    split_pdf_path: str,
    output_epub_path: str,
    book_title: str = "Converted Book",
    author: str = "Unknown",
    lang: str = "ko",
) -> str:
    import markdown as md_lib
    from ebooklib import epub

    print("4/4 EPUB3 전자책 (다크모드/폰/태블릿/E-ink 최적화) 생성 중...")
    book = epub.EpubBook()
    book.set_identifier(f"local-ocr-{int(time.time())}")
    book.set_title(book_title)
    book.set_language(lang)
    book.add_author(author)

    cover_page = None
    try:
        pdf_doc = pymupdf.open(split_pdf_path)
        if len(pdf_doc) > 0:
            pix = pdf_doc[0].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
            cover_pil = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            cover_bytes, cw, ch = _optimize_cover_jpeg(cover_pil)
            try:
                book.set_cover("cover.jpg", cover_bytes, create_page=False)
                cover_page = epub.EpubHtml(title="표지", file_name="cover.xhtml", lang=lang)
                cover_page.content = (
                    f'<?xml version="1.0" encoding="utf-8"?>'
                    f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                    f'<head><title>Cover</title>'
                    f'<style type="text/css">html,body{{margin:0;padding:0;height:100%;width:100%;text-align:center;}}'
                    f'div{{margin:0;padding:0;height:100vh;width:100%;display:flex;align-items:center;justify-content:center;}}'
                    f'svg{{max-width:100%;max-height:100%;width:100%;height:100%;}}</style>'
                    f'</head><body><div>'
                    f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                    f'viewBox="0 0 {cw} {ch}" preserveAspectRatio="xMidYMid meet" width="100%" height="100%">'
                    f'<image width="{cw}" height="{ch}" xlink:href="cover.jpg"/>'
                    f'</svg></div></body></html>'
                )
                book.add_item(cover_page)
            except TypeError:
                book.set_cover("cover.jpg", cover_bytes)
        pdf_doc.close()
    except Exception:
        cover_page = None

    css_text = """
    body {
      color: inherit;
      background: transparent;
      line-height: 1.75;
      word-break: keep-all;
      overflow-wrap: break-word;
      margin: 0;
      padding: 0;
    }
    h1, h2, h3 {
      line-height: 1.35;
      break-after: avoid;
      page-break-after: avoid;
    }
    h1 {
      font-size: 1.5em;
      margin: 1.2em 0 0.7em;
      border-bottom: 1px solid rgba(128, 128, 128, 0.45);
      padding-bottom: 0.3em;
    }
    h2 { font-size: 1.25em; margin: 1.1em 0 0.5em; }
    h3 { font-size: 1.08em; margin: 0.9em 0 0.4em; }
    p { margin: 0.65em 0; text-indent: 0; }
    hr {
      border: none;
      text-align: center;
      margin: 1.4em 0;
    }
    hr::after {
      content: "* * *";
      letter-spacing: 0.45em;
      opacity: 0.7;
    }
    .part-divider {
      text-align: center;
      padding: 18vh 1em 4em;
    }
    .part-divider h1 {
      border-bottom: none;
      font-size: 1.65em;
      margin-bottom: 0.8em;
    }
    blockquote {
      border-left: 3px solid rgba(128, 128, 128, 0.45);
      padding-left: 0.9em;
      margin: 0.8em 0;
      opacity: 0.9;
    }
    table {
      border-collapse: collapse;
      width: 100%;
      margin: 0.9em 0;
      font-size: 0.88em;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    th, td {
      border: 1px solid rgba(128, 128, 128, 0.35);
      padding: 0.4em 0.5em;
      text-align: left;
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    img {
      max-width: 100%;
      max-height: 85vh;
      width: auto;
      height: auto;
      object-fit: contain;
      display: block;
      margin: 0.9em auto;
      break-inside: avoid;
    }
    pre, code { overflow-wrap: break-word; white-space: pre-wrap; }
    """
    style_item = epub.EpubItem(
        uid="style_book",
        file_name="style/book.css",
        media_type="text/css",
        content=css_text.encode("utf-8"),
    )
    book.add_item(style_item)

    has_h1_or_h2 = bool(re.search(r"^#{1,2}\s+", clean_md, flags=re.MULTILINE))
    raw_sections = (
        [s.strip() for s in re.split(r"(?=^#{1,2}\s+)", clean_md, flags=re.MULTILINE) if s.strip()]
        if has_h1_or_h2
        else [clean_md or "(텍스트 없음)"]
    )
    if not raw_sections:
        raw_sections = [clean_md or "(텍스트 없음)"]

    chapters = []
    toc_raw = []  # list of [epub.Link, children] or epub.Link
    current_h1_group = None

    for i, sec in enumerate(raw_sections):
        first_line = sec.splitlines()[0].strip() if sec else ""
        m_title = re.match(r"^(#{1,3})\s+(.+)$", first_line)
        sec_level = len(m_title.group(1)) if m_title else 0
        chap_title = re.sub(r"[*_`]+", "", m_title.group(2)).strip() if m_title else (
            "서문 / 앞부분" if i == 0 else f"섹션 {i + 1}"
        )

        body_html = md_lib.markdown(sec, extensions=["tables", "fenced_code"])
        chap_file = f"chap_{i + 1:03d}.xhtml"

        sub_groups = []  # [(h2_link, [h3_link, ...]), ...] or h3_link
        sub_counter = 0

        def _inject_sub_id(match):
            nonlocal sub_counter
            tag = match.group(1).lower()
            attrs = match.group(2) or ""
            inner_html = match.group(3)
            # Only create sub-anchors for headings *below* the section's own split heading
            if (sec_level == 1 and tag == "h2") or (sec_level == 2 and tag == "h2"):
                return match.group(0)
            sub_counter += 1
            anchor_id = f"sub_{sub_counter}"
            plain_sub = html.unescape(re.sub(r"<[^>]+>", "", inner_html)).strip()
            if plain_sub:
                lnk = epub.Link(f"{chap_file}#{anchor_id}", plain_sub[:120], f"chap_{i + 1}_{anchor_id}")
                if tag == "h2":
                    sub_groups.append([lnk, []])
                elif tag == "h3" and sub_groups and isinstance(sub_groups[-1], list):
                    sub_groups[-1][1].append(lnk)
                else:
                    sub_groups.append(lnk)
            return f'<{tag} id="{anchor_id}"{attrs}>{inner_html}</{tag}>'

        body_html = re.sub(
            r"<(h[23])([^>]*)>(.*?)</\1>",
            _inject_sub_id,
            body_html,
            flags=re.IGNORECASE | re.DOTALL,
        )

        sub_links = []
        for grp in sub_groups:
            if isinstance(grp, list):
                h2_lnk, h3_list = grp
                sub_links.append((h2_lnk, h3_list) if h3_list else h2_lnk)
            else:
                sub_links.append(grp)

        # Style short Part divider / epigraph pages as centered cards instead of sparse top-aligned text
        plain_sec_body = re.sub(r"^#{1,3}\s+.*$", "", sec, count=1, flags=re.MULTILINE).strip()
        if sec_level == 1 and len(plain_sec_body) <= 250:
            body_html = f'<div class="part-divider">{body_html}</div>'

        chap = epub.EpubHtml(title=chap_title, file_name=chap_file, lang=lang)
        chap.content = (
            f"<html><head><title>{html.escape(chap_title)}</title></head>"
            f"<body>{body_html}</body></html>"
        )
        chap.add_item(style_item)
        book.add_item(chap)
        chapters.append(chap)

        chap_link = epub.Link(chap_file, chap_title, f"chap_{i + 1}")
        if sec_level == 1:
            current_h1_group = [chap_link, list(sub_links)]
            toc_raw.append(current_h1_group)
        elif sec_level == 2:
            node = (chap_link, sub_links) if sub_links else chap_link
            if current_h1_group is not None:
                current_h1_group[1].append(node)
            else:
                toc_raw.append(node)
        else:
            current_h1_group = None
            toc_raw.append((chap_link, sub_links) if sub_links else chap_link)

    toc_entries = []
    for entry in toc_raw:
        if isinstance(entry, list):
            lnk, children = entry
            toc_entries.append((lnk, children) if children else lnk)
        else:
            toc_entries.append(entry)

    book.toc = tuple(toc_entries)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ([cover_page, "nav"] + chapters) if cover_page is not None else (["nav"] + chapters)

    epub.write_epub(output_epub_path, book, {})
    print(f"✅ EPUB 생성 완료: {output_epub_path} (챕터 {len(chapters)}개)")
    return output_epub_path


# ---------------------------------------------------------------------------
# Zero-API Clipboard Round-Trip Gemini TOC Review (Shift+Alt+G)
# ---------------------------------------------------------------------------
def _build_manual_toc_prompt(
    entries: List[Dict[str, Any]],
    stage1_levels: List[int],
    book_name: str = "",
    printed_toc_pages: Optional[List[int]] = None,
    printed_toc_text: str = "",
    per_page_md: Optional[List[str]] = None,
) -> str:
    lines = []
    for e, lv in zip(entries, stage1_levels):
        lines.append(f'{e["id"]} | p.{e["page_num"]} | L{lv} | {e["title"]}')

    cover_hint = ""
    if per_page_md:
        raw_p1 = _strip_viewer_footers_text(per_page_md[0] or "")
        raw_p1 = re.sub(r"^#{1,3}\s*", "", raw_p1, flags=re.MULTILINE)
        cover_hint = re.sub(r"\s+", " ", raw_p1).strip()[:200]

    parts: List[str] = [
        "당신은 한국어 출판·도서 편집 전문가입니다.",
        "API 없이 당신의 **Google 웹 검색 + 깊은 추론**으로 아래 책의 **완벽한 정식 계층 목차(L1/L2/L3)와 정확한 본문 PDF 페이지 번호**를 완성해 주세요.\n",
        "■ 대상 도서 정보",
    ]
    if book_name:
        parts.append(f"- 책 제목: {book_name}")
    if cover_hint:
        parts.append(f"- 표지/출판 정보 (1쪽 OCR): {cover_hint}")
    if per_page_md:
        parts.append(f"- 총 PDF 페이지 수: {len(per_page_md)}쪽 (※ 인쇄 쪽수가 아니라 반드시 아래 색인의 PDF `p.숫자`를 사용!)")
    parts.append("")

    parts.extend([
        "■ 반드시 순서대로 수행할 작업",
        "[1단계: Google 웹 검색 필수]",
        f'- "{book_name or "이 책"}" + 표지/출판사 정보로 Google(교보문고·알라딘·YES24·출판사 도서 정보)을 검색해 **정식 한국어판 목차(부·장·절·소제목·부록)**를 먼저 확인하세요.',
        "- 검색으로 출판사 공식 목차를 확인하면 OCR 오탈자와 띄어쓰기, 누락된 장/절, 상위·하위 계층 구조를 정확히 알 수 있습니다.",
        "",
        "[2단계: 인쇄 차례 + 본문 페이지/소제목 색인 대조 및 추론]",
        "- 아래 [인쇄된 차례 원문]과 [1차 자동 매칭 목차], [본문 페이지별 첫 줄 · 소제목 색인]을 공식 목차와 하나씩 대조하세요.",
        "- 각 항목의 `page`는 반드시 아래 색인에 적힌 **PDF 페이지 번호(`p.숫자`)**를 쓰세요.",
        "- OCR 노이즈로 제목이 일부 깨졌거나 색인 첫 줄에 안 보이더라도 앞뒤 장·절의 흐름과 소제목 단서를 추론해 정확한 시작 페이지를 추정하세요.",
        "- 부록·스터디 가이드처럼 앞의 본문 제목이 뒤에 다시 반복되면 **부록 하위(L2/L3)**로 분리해 본문 첫 등장 페이지와 절대 섞이지 않게 하세요.",
        "- 소제목(`1. ...`, `A. ...` 등)이 색인에서 확인되는 경우, **L3 세부 목차**로 적극적으로 포함해 3단계 계층을 완성하세요.",
        "",
        "[3단계: 오탈자 완전 교정 & 노이즈 제거]",
        "- 출판사 공식 목차와 한국어 맞춤법을 기준으로 OCR 오탈자·띄어쓰기를 완벽하게 고치세요.",
        "  (예: '케이플타운선약'→'케이프타운 서약', '검손'→'겸손', 'IB'→'IIB', 'E'→'IIE', '선교를사랑한다'→'선교를 사랑한다')",
        "- 차례 페이지 자체(p.9~10 등), 본문 문장, 각주 조각('하기 때문이다.2)' 등), 출판사 로고('IVp'), 뷰어 진행바('5%/...'), URL은 절대 포함하지 마세요.",
        "",
        "[4단계: 출력 형식 (매우 중요)]",
        "- 첫 번째 항목은 반드시 `level: 1`이어야 하며, `1 -> 3`처럼 단계를 건너뛰지 마세요.",
        "- `level`: `1` = 대제목/부/편/머리말/서문/결론/부록, `2` = 장/주요 절(예: `1.`, `IIA.`, `부록 1:`), `3` = 세부 소제목.",
        "- **앞뒤 설명 없이 아래 형식의 ` ```json ` 코드 블록 하나만** 출력하세요:",
        "```json",
        '[',
        '  {"level": 1, "title": "추천의 글", "page": 2},',
        '  {"level": 1, "title": "머리말", "page": 11},',
        '  {"level": 1, "title": "1부. 우리가 사랑하는 주님을 위하여: 케이프타운 신앙고백", "page": 25},',
        '  {"level": 2, "title": "1. 우리는 하나님이 먼저 우리를 사랑하셨기에 하나님을 사랑한다", "page": 26},',
        '  {"level": 3, "title": "A. 세부 소제목 (색인에서 확인되는 경우)", "page": 26}',
        ']',
        "```",
        "",
    ])

    if printed_toc_pages and printed_toc_text:
        p_label = f"p.{printed_toc_pages[0]}" if len(printed_toc_pages) == 1 else f"p.{printed_toc_pages[0]}~{printed_toc_pages[-1]}"
        parts.append(f"[인쇄된 차례 원문 ({p_label} — OCR 오탈자 교정 대상)]")
        parts.append(printed_toc_text[:4500])
        parts.append("")

    parts.append("[1차 자동 매칭 목차]")
    parts.append("\n".join(lines) if lines else "(없음)")
    parts.append("")

    if per_page_md:
        idx_text = _build_page_start_index(per_page_md)
        if idx_text:
            parts.append("[본문 페이지별 첫 줄 · 소제목 색인 (정확한 PDF page 번호 매칭용)]")
            parts.append(idx_text)
            parts.append("")

    return "\n".join(parts)


def _save_toc_review_bundle(
    book_dir: str,
    base: str,
    split_pdf: str,
    per_page_md: List[str],
    heading_entries: List[Dict[str, Any]],
    stage1_levels: List[int],
    current_levels: Optional[List[int]] = None,
    printed_toc_pages: Optional[List[int]] = None,
    printed_toc_text: str = "",
    toc_source: str = "auto",
) -> Tuple[str, str]:
    meta_path = os.path.join(book_dir, f"{base}_toc_meta.json")
    prompt_path = os.path.join(book_dir, f"{base}_toc_prompt.txt")
    eff_current = list(current_levels) if current_levels is not None else list(stage1_levels)
    meta_payload = {
        "book_name": base,
        "split_pdf": split_pdf,
        "per_page_md": per_page_md,
        "heading_entries": heading_entries,
        "stage1_levels": stage1_levels,
        "current_levels": eff_current,
        "printed_toc_pages": list(printed_toc_pages or []),
        "printed_toc_text": printed_toc_text or "",
        "toc_source": toc_source,
    }
    tmp_meta = f"{meta_path}.tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False)
    os.replace(tmp_meta, meta_path)

    prompt_text = _build_manual_toc_prompt(
        heading_entries,
        eff_current,
        book_name=base,
        printed_toc_pages=printed_toc_pages,
        printed_toc_text=printed_toc_text,
        per_page_md=per_page_md,
    )
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(prompt_text)

    return meta_path, prompt_path


def _find_toc_meta_file(book_dir: str) -> str:
    if not os.path.isdir(book_dir):
        raise FileNotFoundError(f"폴더를 찾을 수 없습니다: {book_dir}")
    for fn in sorted(os.listdir(book_dir)):
        if fn.endswith("_toc_meta.json"):
            return os.path.join(book_dir, fn)
    raise FileNotFoundError(f"'{book_dir}' 안에 *_toc_meta.json 파일이 없습니다. 먼저 OCR 변환을 1회 실행해 주세요.")


def _normalize_levels_with_drops(raw_levels: List[int]) -> List[int]:
    """Enforce tree nesting on levels 1..3 while preserving 0 (dropped noise heading)."""
    out: List[int] = []
    prev_level = 0
    for lv in raw_levels:
        iv = int(lv)
        if iv <= 0:
            out.append(0)
            continue
        iv = max(1, min(3, iv))
        if prev_level == 0:
            iv = 1
        elif iv > prev_level + 1:
            iv = prev_level + 1
        out.append(iv)
        prev_level = iv
    return out


def _rebuild_outputs_from_toc(
    book_dir: str,
    base: str,
    split_pdf: str,
    per_page_md: List[str],
    heading_entries: List[Dict[str, Any]],
    final_levels: List[int],
    stage1_levels: List[int],
    printed_toc_pages: Optional[List[int]] = None,
    printed_toc_text: str = "",
    toc_source: str = "auto",
) -> Dict[str, str]:
    structured_items = [
        {"level": int(lv), "title": e["title"], "page_num": int(e["page_num"])}
        for e, lv in zip(heading_entries, final_levels)
        if int(lv) > 0
    ]
    final_toc = [[it["level"], it["title"][:120], it["page_num"]] for it in structured_items]

    clean_md = clean_korean_markdown(
        per_page_md,
        use_kiwi=True,
        structured_toc=structured_items,
    )

    outputs: Dict[str, str] = {}
    md_path = os.path.join(book_dir, f"{base}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(clean_md)
    outputs["md"] = md_path

    pdf_path = os.path.join(book_dir, f"{base}_structured.pdf")
    build_structured_pdf(split_pdf, final_toc, pdf_path, book_title=base)
    outputs["pdf"] = pdf_path

    epub_path = os.path.join(book_dir, f"{base}.epub")
    build_epub_from_markdown(clean_md, split_pdf, epub_path, book_title=base)
    outputs["epub"] = epub_path

    _save_toc_review_bundle(
        book_dir,
        base,
        split_pdf,
        per_page_md,
        heading_entries,
        stage1_levels,
        current_levels=final_levels,
        printed_toc_pages=printed_toc_pages,
        printed_toc_text=printed_toc_text,
        toc_source=toc_source,
    )
    return outputs


def apply_level_list(book_dir: str, new_levels: List[int], titles: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Re-build <book>.md, <book>_structured.pdf, and <book>.epub in ~2-5 seconds from
    an ordered list of heading levels (0=remove, 1=L1, 2=L2, 3=L3) and optional edited titles.
    """
    meta_path = _find_toc_meta_file(book_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    base = meta["book_name"]
    split_pdf = meta["split_pdf"]
    if not os.path.exists(split_pdf):
        cand = os.path.join(book_dir, f"{base}_split.pdf")
        if os.path.exists(cand):
            split_pdf = cand
        else:
            raise FileNotFoundError(f"분할 PDF를 찾을 수 없습니다: {split_pdf}")

    per_page_md: List[str] = meta["per_page_md"]
    heading_entries: List[Dict[str, Any]] = [dict(e) for e in meta["heading_entries"]]
    stage1_levels: List[int] = meta["stage1_levels"]

    if len(new_levels) != len(heading_entries):
        raise ValueError(f"목차 수준 개수({len(new_levels)})가 제목 개수({len(heading_entries)})와 일치하지 않습니다.")

    if titles is not None and len(titles) == len(heading_entries):
        for e, t in zip(heading_entries, titles):
            clean_t = re.sub(r"\s+", " ", str(t or "")).strip()
            if clean_t:
                e["title"] = clean_t[:120]

    final_levels = _normalize_levels_with_drops(new_levels)
    dropped = sum(1 for lv in final_levels if lv == 0)
    changed = sum(1 for a, b in zip(stage1_levels, final_levels) if a != b)
    print(f"✨ 목차 변경사항 반영 중: 수준 변경 {changed}개, 노이즈 제거 {dropped}개")

    outputs = _rebuild_outputs_from_toc(
        book_dir=book_dir,
        base=base,
        split_pdf=split_pdf,
        per_page_md=per_page_md,
        heading_entries=heading_entries,
        final_levels=final_levels,
        stage1_levels=stage1_levels,
        printed_toc_pages=meta.get("printed_toc_pages") or [],
        printed_toc_text=meta.get("printed_toc_text") or "",
        toc_source=meta.get("toc_source") or "manual",
    )

    print(f"🎉 [{base}] 목차 재조립 완료!")
    for k, v in outputs.items():
        print(f"   - {k.upper()}: {v}")
    return {"outputs": outputs, "levels": final_levels, "changed": changed, "dropped": dropped}


def apply_structured_toc(
    book_dir: str,
    structured_items: List[Dict[str, Any]],
    toc_source: str = "gemini",
) -> Dict[str, Any]:
    """Replace the book's TOC with an authoritative rich list [{level, title, page_num}] and rebuild all 3 outputs."""
    meta_path = _find_toc_meta_file(book_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    base = meta["book_name"]
    split_pdf = meta["split_pdf"]
    if not os.path.exists(split_pdf):
        cand = os.path.join(book_dir, f"{base}_split.pdf")
        if os.path.exists(cand):
            split_pdf = cand
        else:
            raise FileNotFoundError(f"분할 PDF를 찾을 수 없습니다: {split_pdf}")

    per_page_md: List[str] = meta["per_page_md"]
    norm_lvls = _enforce_toc_tree([int(it["level"]) for it in structured_items])
    entries: List[Dict[str, Any]] = []
    for i, (it, lv) in enumerate(zip(structured_items, norm_lvls)):
        entries.append({
            "id": i,
            "level": lv,
            "title": re.sub(r"\s+", " ", str(it["title"])).strip()[:120],
            "page_num": max(1, min(len(per_page_md), int(it["page_num"]))),
            "line_h_ratio": float(it.get("line_h_ratio", 0.05 if lv == 1 else 0.042)),
            "y_ratio": float(it.get("y_ratio", 0.1)),
            "source": toc_source,
        })

    outputs = _rebuild_outputs_from_toc(
        book_dir=book_dir,
        base=base,
        split_pdf=split_pdf,
        per_page_md=per_page_md,
        heading_entries=entries,
        final_levels=norm_lvls,
        stage1_levels=list(norm_lvls),
        printed_toc_pages=meta.get("printed_toc_pages") or [],
        printed_toc_text=meta.get("printed_toc_text") or "",
        toc_source=toc_source,
    )
    print(f"🎉 [{base}] 정식 목차 {len(entries)}개 반영 및 재조립 완료!")
    return {"outputs": outputs, "entries": entries, "levels": norm_lvls}


def apply_reviewed_toc(book_dir: str, reviewed_json_text: str) -> Dict[str, str]:
    """
    Re-build <book>.md, <book>_structured.pdf, and <book>.epub without re-running OCR.
    Supports BOTH:
      1. Rich authoritative TOC: [{"level": 1, "title": "...", "page": 26}, ...]
      2. Legacy ID-based updates: [{"id": 0, "level": 1, "title": "(optional)"}, ...]
    """
    parsed = _extract_json_array(reviewed_json_text)
    if not parsed:
        raise ValueError("클립보드/파일에서 올바른 JSON 배열([{...}])을 찾을 수 없습니다.")

    meta_path = _find_toc_meta_file(book_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    total_pages = len(meta.get("per_page_md") or [])
    rich = _parse_rich_toc_array(parsed, total_pages=total_pages)
    if rich:
        res = apply_structured_toc(book_dir, rich, toc_source="gemini")
        return res["outputs"]

    heading_entries: List[Dict[str, Any]] = meta["heading_entries"]
    updated = list(meta.get("current_levels") or meta["stage1_levels"])
    titles = [str(e.get("title", "")) for e in heading_entries]
    valid_ids = {int(e["id"]): i for i, e in enumerate(heading_entries)}
    applied_count = 0
    for item in parsed:
        if not isinstance(item, dict) or "id" not in item or "level" not in item:
            continue
        try:
            item_id = int(item["id"])
            lv = int(item["level"])
        except Exception:
            continue
        if item_id in valid_ids:
            idx = valid_ids[item_id]
            updated[idx] = 0 if lv <= 0 else max(1, min(3, lv))
            if item.get("title"):
                titles[idx] = str(item["title"]).strip()
            applied_count += 1

    if applied_count == 0:
        raise ValueError("JSON에 유효한 목차 항목({level, title, page} 또는 {id, level})이 없습니다.")

    res = apply_level_list(book_dir, updated, titles=titles)
    return res["outputs"]


def _load_ocr_from_book_dir(book_dir: str) -> Tuple[str, str, List[str], List[Dict[str, Any]]]:
    """Load saved per_page_md and headings_meta from chunks/*.json (preferred) or *_toc_meta.json."""
    base = os.path.basename(os.path.normpath(book_dir))
    split_pdf = os.path.join(book_dir, f"{base}_split.pdf")
    chunks_dir = os.path.join(book_dir, "chunks")
    all_md: List[str] = []
    all_meta: List[Dict[str, Any]] = []

    if os.path.isdir(chunks_dir):
        chunk_files = sorted(fn for fn in os.listdir(chunks_dir) if fn.startswith("chunk_") and fn.endswith(".json"))
        if chunk_files:
            for fn in chunk_files:
                with open(os.path.join(chunks_dir, fn), "r", encoding="utf-8") as f:
                    data = json.load(f)
                start_p = int(data.get("start_page", 0))
                all_md.extend(data.get("per_page_md", []))
                for hm in (data.get("headings_meta") or []):
                    entry = dict(hm)
                    entry["page_num"] = start_p + int(entry.get("page_offset", 0)) + 1
                    all_meta.append(entry)

    if not all_md:
        meta_path = _find_toc_meta_file(book_dir)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        base = meta["book_name"]
        split_pdf = meta.get("split_pdf") or os.path.join(book_dir, f"{base}_split.pdf")
        all_md = meta.get("per_page_md") or []

    if not os.path.isfile(split_pdf):
        raise FileNotFoundError(f"분할 PDF를 찾을 수 없습니다: {split_pdf}")
    return base, split_pdf, all_md, all_meta


def _build_initial_toc_and_source(
    per_page_md: List[str],
    headings_meta: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[int], List[int], str, str]:
    """
    Prefer printed TOC auto-detection + monotonic body matching when available;
    otherwise fall back to filtered visual heading detection.
    Returns (entries, levels, printed_toc_pages, printed_toc_text, toc_source).
    """
    toc_pages, toc_text = _detect_printed_toc_pages(per_page_md)
    if toc_pages and toc_text:
        parsed_items = _parse_printed_toc_items(toc_text)
        matched = _match_printed_toc_to_body(parsed_items, per_page_md, toc_pages)
        if len(matched) >= 3:
            p_label = f"p.{toc_pages[0]}" if len(toc_pages) == 1 else f"p.{toc_pages[0]}~{toc_pages[-1]}"
            print(f"📑 인쇄된 목차 감지 성공 ({p_label}) → 본문 매칭 {len(matched)}개 항목!")
            return matched, [e["level"] for e in matched], toc_pages, toc_text, "printed_toc"

    fallback_entries = _collect_heading_entries(per_page_md, headings_meta)
    fallback_levels = _assign_visual_heading_levels(fallback_entries)
    for e, lv in zip(fallback_entries, fallback_levels):
        e["level"] = lv
        e["source"] = "visual"
    return fallback_entries, fallback_levels, toc_pages, toc_text, "visual"


def reprocess_book_structure(
    book_dir: str,
    gemini_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Re-run ONLY Stage 3 (printed TOC + optional Gemini+Search + Korean repair) and Stage 4 (no OCR!)."""
    t0 = time.time()
    base, split_pdf, per_page_md, headings_meta = _load_ocr_from_book_dir(book_dir)
    entries, stage1_levels, toc_pages, toc_text, toc_source = _build_initial_toc_and_source(per_page_md, headings_meta)

    final_levels, rich_toc = review_toc_with_gemini(
        entries,
        stage1_levels,
        api_key=gemini_key,
        model=gemini_model,
        book_name=base,
        printed_toc_pages=toc_pages,
        printed_toc_text=toc_text,
        per_page_md=per_page_md,
    )
    if rich_toc:
        entries = rich_toc
        stage1_levels = [e["level"] for e in rich_toc]
        final_levels = list(stage1_levels)
        toc_source = "gemini_search"

    outputs = _rebuild_outputs_from_toc(
        book_dir=book_dir,
        base=base,
        split_pdf=split_pdf,
        per_page_md=per_page_md,
        heading_entries=entries,
        final_levels=final_levels,
        stage1_levels=stage1_levels,
        printed_toc_pages=toc_pages,
        printed_toc_text=toc_text,
        toc_source=toc_source,
    )
    elapsed = round(time.time() - t0, 1)
    print(f"🎉 [{base}] 목차/본문 재구성 완료! ({elapsed}초, 소스={toc_source}, 목차 {sum(1 for l in final_levels if l > 0)}개)")
    return {
        "outputs": outputs,
        "entries": entries,
        "levels": final_levels,
        "printed_toc_pages": toc_pages,
        "toc_source": toc_source,
        "elapsed": elapsed,
    }


def _set_clipboard(text: str) -> bool:
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        r.clipboard_clear()
        r.clipboard_append(text)
        r.update()
        r.destroy()
        return True
    except Exception:
        pass
    try:
        import subprocess
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", "$input | Set-Clipboard"],
            input=text,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return True
    except Exception:
        return False


def _get_clipboard() -> str:
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        val = r.clipboard_get()
        r.destroy()
        return val or ""
    except Exception:
        pass
    try:
        import subprocess
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return res.stdout or ""
    except Exception:
        return ""


def _pick_recent_book_dir(output_root: str) -> Optional[str]:
    if not os.path.isdir(output_root):
        return None
    candidates = []
    for name in os.listdir(output_root):
        full = os.path.join(output_root, name)
        if not os.path.isdir(full):
            continue
        for fn in os.listdir(full):
            if fn.endswith("_toc_meta.json"):
                candidates.append((os.path.getmtime(os.path.join(full, fn)), full))
                break
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def interactive_toc_review(book_dir: Optional[str], output_root: str) -> int:
    target_dir = book_dir
    if not target_dir:
        target_dir = _pick_recent_book_dir(output_root)
    if not target_dir:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            target_dir = filedialog.askdirectory(title="목차를 검토할 책 폴더를 선택하세요", initialdir=output_root)
            root.destroy()
        except Exception:
            target_dir = None
    if not target_dir:
        print("목차 검토 대상 책 폴더를 찾을 수 없습니다.")
        return 1

    meta_path = _find_toc_meta_file(target_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    base = meta["book_name"]
    prompt_path = os.path.join(target_dir, f"{base}_toc_prompt.txt")
    prompt_text = _build_manual_toc_prompt(meta["heading_entries"], meta["stage1_levels"])
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write(prompt_text)

    copied = _set_clipboard(prompt_text)
    print("\n========================================================")
    print(f"  📚 대상 책: {base} (제목 후보 {len(meta['heading_entries'])}개)")
    print("========================================================")
    if copied:
        print("1. 프롬프트가 클립보드에 자동 복사되었습니다!")
    else:
        print(f"1. 클립보드 복사 실패 → 직접 파일 열기: {prompt_path}")
    print("2. [Shift+Alt+G] 로 제미나이를 열고 [Ctrl+V] → [Enter] 를 누르세요.")
    print("3. 제미나이 답변의 JSON 배열을 복사([Ctrl+C])하세요.")
    print("4. 이 창으로 돌아와 [Enter] 를 누르면 1~2초 만에 PDF/EPUB/MD를 다시 만듭니다!")
    print("   (취소하려면 q 입력 후 Enter)\n")

    while True:
        user_in = input("JSON 복사 완료 후 [Enter] (취소: q): ").strip()
        if user_in.lower() == "q":
            print("취소했습니다.")
            return 0
        clip = _get_clipboard()
        if "당신은 한국어 도서 편집자입니다" in clip:
            print("⚠️ 클립보드에 아직 프롬프트가 들어 있습니다. 제미나이의 답변 JSON을 복사([Ctrl+C])한 뒤 다시 Enter를 눌러주세요.")
            continue
        try:
            apply_reviewed_toc(target_dir, clip)
            if os.name == "nt" and not os.environ.get("NO_OPEN_EXPLORER"):
                try:
                    os.startfile(target_dir)
                except Exception:
                    pass
            return 0
        except Exception as exc:
            print(f"⚠️ 적용 실패: {exc}\n다시 JSON 배열 전체를 복사([Ctrl+C])한 뒤 Enter를 눌러주세요.")


# ---------------------------------------------------------------------------
# End-to-End Book Runner & CLI
# ---------------------------------------------------------------------------
def process_book(
    input_pdf_path: str,
    output_dir: str,
    workers: int = 8,
    chunk_pages: int = 20,
    backend: str = "auto",
    split_mode: str = "auto",
    skip_blank: bool = True,
    resume: bool = True,
    gemini_key: str = "",
    gemini_model: str = "gemini-2.5-flash",
    render_dpi: int = 160,
    scan_mode: bool = False,
    book_name: Optional[str] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, str]:
    effective_dpi = max(render_dpi, 200) if scan_mode else render_dpi
    if book_name:
        base = book_name.strip()
    else:
        base = os.path.splitext(os.path.basename(input_pdf_path))[0]
        for suffix in ("_image", "_split"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        if base == "input":
            base = os.path.basename(os.path.dirname(os.path.abspath(input_pdf_path))) or "book"

    book_dir = os.path.join(output_dir, base)
    os.makedirs(book_dir, exist_ok=True)
    mode_desc = " [종이책 스캔 보정 ON]" if scan_mode else ""
    print(f"\n================ [{base}] 변환 시작{mode_desc} ================")
    t_total = time.time()

    def _emit(stage: str, pct: float, msg: str, **extra: Any) -> None:
        if progress_cb:
            payload = {"stage": stage, "percent": round(pct, 1), "message": msg}
            payload.update(extra)
            progress_cb(payload)

    split_pdf = os.path.join(book_dir, f"{base}_split.pdf")
    is_full_color, fc_ratio = _detect_full_color_book(input_pdf_path)
    if is_full_color:
        print(
            f"🎨 풀컬러 도서(만화/화보) 자동 감지 (컬러 페이지 {fc_ratio * 100:.0f}%) "
            f"→ 원본 화질·색감 보존 PDF 전용 모드로 변환합니다 (OCR/EPUB 생략)"
        )
        _emit("split", 5.0, f"풀컬러 도서 감지 ({fc_ratio * 100:.0f}%) — 원본 화질·색감 보존 PDF 생성 중...")
        if not (resume and os.path.exists(split_pdf) and os.path.getsize(split_pdf) > 0):
            split_spread_pdf_parallel(
                input_pdf_path,
                split_pdf,
                split_mode=split_mode,
                skip_blank=skip_blank,
                render_dpi=max(effective_dpi, 200),
                jpeg_quality=92,
                max_side_px=2400,
                workers=workers,
                scan_mode=False,
                preserve_color_hq=True,
                progress_cb=progress_cb,
            )
        struct_pdf = os.path.join(book_dir, f"{base}_structured.pdf")
        build_structured_pdf(split_pdf, [], struct_pdf, book_title=base)
        total_sec = round(time.time() - t_total, 1)
        print(f"🎉 [{base}] 풀컬러 원본 화질 PDF 완료! 소요 시간: {total_sec}초")
        print(f"   - PDF: {struct_pdf}")
        _emit("done", 100.0, f"풀컬러 원본 화질 PDF 완료! ({total_sec}초)")
        return {"pdf": struct_pdf}

    if resume and os.path.exists(split_pdf) and os.path.getsize(split_pdf) > 0:
        print(f"⏭️ 기존 분할 PDF 재사용: {split_pdf}")
        _emit("split", 15.0, "기존 분할 PDF 재사용")
    else:
        split_spread_pdf_parallel(
            input_pdf_path,
            split_pdf,
            split_mode=split_mode,
            skip_blank=skip_blank,
            render_dpi=effective_dpi,
            max_side_px=2000 if scan_mode else 1600,
            workers=workers,
            scan_mode=scan_mode,
            progress_cb=progress_cb,
        )

    per_page_md, headings_meta = run_rapidocr_parallel(
        split_pdf,
        work_dir=book_dir,
        chunk_pages=chunk_pages,
        workers=workers,
        backend=backend,
        render_dpi=effective_dpi,
        resume=resume,
        scan_mode=scan_mode,
        progress_cb=progress_cb,
    )

    _emit("structure", 83.0, "인쇄 목차 감지 · 제미나이 검색 구조화 · 한국어 띄어쓰기/단어 보정 중...")
    heading_entries, stage1_levels, toc_pages, toc_text, toc_source = _build_initial_toc_and_source(
        per_page_md, headings_meta
    )
    final_levels, rich_toc = review_toc_with_gemini(
        heading_entries,
        stage1_levels,
        api_key=gemini_key,
        model=gemini_model,
        book_name=base,
        printed_toc_pages=toc_pages,
        printed_toc_text=toc_text,
        per_page_md=per_page_md,
    )
    if rich_toc:
        heading_entries = rich_toc
        stage1_levels = [e["level"] for e in rich_toc]
        final_levels = list(stage1_levels)
        toc_source = "gemini_search"

    _emit("export", 91.0, "구조화 PDF · EPUB3 · Markdown 파일 생성 중...")
    outputs = _rebuild_outputs_from_toc(
        book_dir=book_dir,
        base=base,
        split_pdf=split_pdf,
        per_page_md=per_page_md,
        heading_entries=heading_entries,
        final_levels=final_levels,
        stage1_levels=stage1_levels,
        printed_toc_pages=toc_pages,
        printed_toc_text=toc_text,
        toc_source=toc_source,
    )
    prompt_path = os.path.join(book_dir, f"{base}_toc_prompt.txt")
    print(f"📝 제미나이 수동 목차 검토용 파일 저장됨: {prompt_path}")

    total_sec = round(time.time() - t_total, 1)
    print(f"🎉 [{base}] 전체 완료! 소요 시간: {total_sec}초")
    print(f"   📁 저장 폴더: {book_dir}")
    for k, v in outputs.items():
        print(f"   - {k.upper()}: {v}")
    _emit("done", 100.0, f"전체 완료! ({total_sec}초)")
    return outputs


def _pick_pdfs_with_dialog() -> List[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        downloads = os.path.join(os.path.expanduser("~"), "Downloads")
        init_dir = downloads if os.path.isdir(downloads) else os.path.expanduser("~")
        selected = filedialog.askopenfilenames(
            title="변환할 *_image.pdf 파일을 선택하세요 (여러 권 동시 가능)",
            initialdir=init_dir,
            filetypes=[("PDF Files", "*.pdf")],
        )
        root.destroy()
        return list(selected)
    except Exception as exc:
        print(f"파일 선택 창을 열 수 없습니다: {exc}")
        return []


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(script_dir, ".env"))

    cpu_count = os.cpu_count() or 4
    default_workers = min(8, max(2, cpu_count // 2))
    default_out = os.path.join(os.path.expanduser("~"), "Downloads", "AutoOCR_Output")

    parser = argparse.ArgumentParser(description="Local High-Speed Parallel Korean Book OCR -> PDF/EPUB/MD")
    parser.add_argument("pdfs", nargs="*", help="PDF files to process (drag-and-drop or CLI args)")
    parser.add_argument("--output-dir", default=default_out, help="Output root directory")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"Parallel worker processes (default: {default_workers})")
    parser.add_argument("--chunk-pages", type=int, default=20, help="Pages per resumable checkpoint chunk")
    parser.add_argument("--backend", choices=["auto", "openvino", "onnx"], default="auto", help="OCR inference backend")
    parser.add_argument("--split-mode", choices=["auto", "always", "never"], default="auto", help="2-page spread split mode")
    parser.add_argument("--render-dpi", type=int, default=160, help="Render DPI for split & OCR")
    parser.add_argument("--scan-mode", action="store_true", help="Enable physical book / Google Drive camera scan enhancement (shadow removal, deskew, orientation check, >=200 DPI)")
    parser.add_argument("--gemini-key", default=os.environ.get("GEMINI_API_KEY", ""), help="Optional Gemini API key for 1-call TOC review")
    parser.add_argument("--gemini-model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), help="Gemini model for TOC review")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing split PDF and chunk checkpoints")
    parser.add_argument("--review-toc", nargs="?", const="", default=None, help="Copy TOC prompt to clipboard for Shift+Alt+G Gemini review and rebuild PDF/EPUB/MD from clipboard JSON")
    parser.add_argument("--book-dir", default="", help="Book output directory for --apply-toc-json")
    parser.add_argument("--apply-toc-json", default="", help="Path to JSON file containing reviewed TOC array")
    parser.add_argument("--restructure", default="", help="Re-run Stage 3+4 (printed TOC + Gemini Search + Korean cleanup) on an existing book folder without re-running OCR")
    args = parser.parse_args()

    # Restructure existing OCR'd book without re-running OCR
    if args.restructure:
        reprocess_book_structure(args.restructure, gemini_key=args.gemini_key, gemini_model=args.gemini_model)
        return 0

    # Non-interactive apply mode
    if args.apply_toc_json:
        target_dir = args.book_dir or _pick_recent_book_dir(args.output_dir)
        if not target_dir:
            print("오류: --book-dir 를 지정하거나 먼저 OCR 변환을 실행해 주세요.")
            return 1
        with open(args.apply_toc_json, "r", encoding="utf-8") as f:
            json_text = f.read()
        apply_reviewed_toc(target_dir, json_text)
        return 0

    # Interactive clipboard round-trip mode (Shift+Alt+G)
    if args.review_toc is not None:
        return interactive_toc_review(args.review_toc or None, args.output_dir)

    raw_inputs = [p for p in args.pdfs if os.path.exists(p)]
    pdf_paths: List[str] = []
    image_inputs: List[str] = []
    temp_pdfs: List[str] = []

    for inp in raw_inputs:
        if os.path.isdir(inp):
            folder_imgs = [
                os.path.join(inp, fn)
                for fn in os.listdir(inp)
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
            ]
            if folder_imgs:
                folder_name = os.path.basename(os.path.normpath(inp)) or "scan_book"
                out_pdf = os.path.join(args.output_dir, folder_name, "input.pdf")
                images_to_pdf(folder_imgs, out_pdf)
                pdf_paths.append(out_pdf)
                temp_pdfs.append(out_pdf)
        elif os.path.isfile(inp):
            ext = os.path.splitext(inp)[1].lower()
            if ext == ".pdf":
                pdf_paths.append(inp)
            elif ext in IMAGE_EXTS:
                image_inputs.append(inp)

    if image_inputs:
        first_stem = os.path.splitext(os.path.basename(sorted(image_inputs, key=_natural_sort_key)[0]))[0]
        clean_stem = re.sub(r"[_\-\s]*\d+$", "", first_stem).strip() or first_stem or "scan_book"
        out_pdf = os.path.join(args.output_dir, clean_stem, "input.pdf")
        images_to_pdf(image_inputs, out_pdf)
        pdf_paths.append(out_pdf)
        temp_pdfs.append(out_pdf)

    if not pdf_paths:
        print("📂 변환할 PDF 파일을 선택해 주세요...")
        pdf_paths = _pick_pdfs_with_dialog()
    if not pdf_paths:
        print("선택된 PDF 파일이 없습니다. 종료합니다.")
        return 0

    eff_scan_mode = bool(args.scan_mode or image_inputs)
    print(
        f"💻 로컬 병렬 OCR 시작 | CPU 논리코어={cpu_count}, 워커={args.workers}, "
        f"백엔드={args.backend.upper()}, 스캔모드={'ON' if eff_scan_mode else 'OFF'}, 저장폴더={args.output_dir}"
    )

    last_book_dir = None
    for pdf_path in pdf_paths:
        out = process_book(
            input_pdf_path=pdf_path,
            output_dir=args.output_dir,
            workers=args.workers,
            chunk_pages=args.chunk_pages,
            backend=args.backend,
            split_mode=args.split_mode,
            resume=not args.no_resume,
            gemini_key=args.gemini_key,
            gemini_model=args.gemini_model,
            render_dpi=args.render_dpi,
            scan_mode=eff_scan_mode,
        )
        if out:
            last_book_dir = os.path.dirname(next(iter(out.values())))

    # Open output folder in Windows Explorer when invoked interactively
    if last_book_dir and os.name == "nt" and not os.environ.get("NO_OPEN_EXPLORER"):
        try:
            os.startfile(last_book_dir)
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
