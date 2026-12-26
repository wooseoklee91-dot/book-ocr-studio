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


def _split_slice_worker(args: Tuple[str, int, int, str, float, bool, int, int]) -> Tuple[int, List[Tuple[float, float, bytes]], int]:
    """Top-level worker for Windows spawn: split a page range into compact single-page JPEGs."""
    input_pdf_path, start_idx, end_idx, split_mode, aspect_threshold, skip_blank, render_dpi, jpeg_quality = args
    doc = pymupdf.open(input_pdf_path)
    zoom = render_dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    gutter_mat = pymupdf.Matrix(40.0 / 72.0, 40.0 / 72.0)

    pages_out: List[Tuple[float, float, bytes]] = []
    dropped_blanks = 0

    try:
        for idx in range(start_idx, end_idx):
            page = doc[idx]
            rect = page.rect
            pw, ph = rect.width, rect.height
            aspect = pw / max(1.0, ph)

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
                pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
                pages_out.append((pw, ph, pix.tobytes("jpeg", jpg_quality=jpeg_quality)))
                del pix
                continue

            # 40 DPI gutter & blank check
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
                halves.append(pymupdf.Rect(rect.x0, rect.y0, gutter_pt, rect.y1))
            if not right_blank:
                halves.append(pymupdf.Rect(gutter_pt, rect.y0, rect.x1, rect.y1))

            for clip in halves:
                pix = page.get_pixmap(matrix=mat, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
                pages_out.append((clip.width, clip.height, pix.tobytes("jpeg", jpg_quality=jpeg_quality)))
                del pix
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
    jpeg_quality: int = 88,
    workers: int = 8,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[str, int]:
    """Split a captured 2-page-spread PDF into clean single pages in parallel across CPU cores."""
    t0 = time.time()
    src = pymupdf.open(input_pdf_path)
    total_src = len(src)
    src.close()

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
    for s_idx in sorted(results_by_start.keys()):
        for w_pt, h_pt, jpg_bytes in results_by_start[s_idx]:
            page = out.new_page(width=w_pt, height=h_pt)
            page.insert_image(pymupdf.Rect(0, 0, w_pt, h_pt), stream=jpg_bytes)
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


def _rapidocr_output_to_markdown(
    output: Any,
    page_height: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Convert RapidOCROutput (.boxes, .txts, .scores) into structured Markdown + heading bbox metadata.
    - Drops isolated running headers / page numbers in top/bottom 6% margin
    - Clusters boxes into horizontal reading-order lines
    - Detects headings by median text height ratio (# >= 1.40x, ## >= 1.18x)
    - Records line_h_ratio and y_ratio for Stage 3 visual hierarchy clustering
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
        if joined:
            line_rows.append({
                "text": joined,
                "y0": line["y0"],
                "y1": line["y1"],
                "h": float(np.median([it["h"] for it in line["items"]])),
            })

    if not line_rows:
        return "", []

    median_h = float(np.median([r["h"] for r in line_rows]))
    blocks: List[str] = []
    headings_meta: List[Dict[str, Any]] = []
    cur_para: List[str] = []
    prev_y1 = None
    safe_page_h = max(1.0, float(page_height))

    def flush_para():
        if cur_para:
            blocks.append(" ".join(cur_para).strip())
            cur_para.clear()

    for row in line_rows:
        ratio = row["h"] / max(1.0, median_h)
        gap = (row["y0"] - prev_y1) if prev_y1 is not None else 0.0
        txt = row["text"]

        if ratio >= 1.40 and len(txt) <= 80:
            flush_para()
            blocks.append(f"# {txt}")
            headings_meta.append({
                "title": txt,
                "line_h_ratio": round(row["h"] / safe_page_h, 5),
                "y_ratio": round(row["y0"] / safe_page_h, 4),
            })
        elif ratio >= 1.18 and len(txt) <= 90:
            flush_para()
            blocks.append(f"## {txt}")
            headings_meta.append({
                "title": txt,
                "line_h_ratio": round(row["h"] / safe_page_h, 5),
                "y_ratio": round(row["y0"] / safe_page_h, 4),
            })
        else:
            if prev_y1 is not None and gap > median_h * 1.45:
                flush_para()
            cur_para.append(txt)

        prev_y1 = row["y1"]

    flush_para()
    return "\n\n".join(blocks).strip(), headings_meta


def _ocr_chunk_worker(args: Tuple[str, int, int, int, int, str, bool]) -> Tuple[int, int, int, float]:
    """Top-level worker: OCR one page chunk and save its atomic JSON checkpoint."""
    split_pdf_path, chunk_idx, start_p, end_p, render_dpi, cp_path, scan_mode = args
    global _WORKER_OCR_ENGINE

    t0 = time.time()
    zoom = render_dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    doc = pymupdf.open(split_pdf_path)

    per_page_md: List[str] = []
    headings_meta: List[Dict[str, Any]] = []

    try:
        for local_idx, p_idx in enumerate(range(start_p, end_p)):
            pix = doc[p_idx].get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
            # RapidOCR (OpenCV) expects BGR uint8 HxWx3 contiguous array
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            h_px = pix.height
            del pix, rgb

            if scan_mode:
                bgr = _enhance_camera_scan(bgr)

            out = _WORKER_OCR_ENGINE(bgr)
            del bgr

            page_md, page_h_meta = _rapidocr_output_to_markdown(out, h_px)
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
    for idx in range(num_chunks):
        with open(chunk_path(idx), "r", encoding="utf-8") as f:
            data = json.load(f)
        start_p = int(data.get("start_page", 0))
        all_per_page_md.extend(data.get("per_page_md", []))
        for hm in (data.get("headings_meta") or []):
            entry = dict(hm)
            entry["page_num"] = start_p + int(entry.get("page_offset", 0)) + 1
            all_headings_meta.append(entry)

    return all_per_page_md, all_headings_meta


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
            if not title or len(title) < 2:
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


def review_toc_with_gemini(
    entries: List[Dict[str, Any]],
    stage1_levels: List[int],
    api_key: str = "",
    model: str = "gemini-2.5-flash",
) -> List[int]:
    """Optional single-call Gemini review of ONLY the compact heading list (~2KB)."""
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key or len(entries) <= 1:
        return stage1_levels

    print(f"🧠 2차 목차 검토 중 (Gemini {model}, 제목 {len(entries)}개 · 1회 호출)...")
    updated = list(stage1_levels)
    batch_size = 180
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

    try:
        for start in range(0, len(entries), batch_size):
            c_entries = entries[start : start + batch_size]
            c_levels = updated[start : start + batch_size]
            lines = []
            for e, lv in zip(c_entries, c_levels):
                lh = float(e.get("line_h_ratio", 0.0))
                h_str = f"h={lh * 100:.1f}%" if lh > 0 else "h=?"
                pos_str = "top" if float(e.get("y_ratio", 0.5)) < 0.25 else "mid"
                lines.append(f'{e["id"]} | p.{e["page_num"]} | {h_str} | {pos_str} | L{lv} | {e["title"]}')

            prompt = (
                "당신은 한국어 도서 편집자입니다. 아래 제목 목록을 책의 상식·문맥·글자높이비율·페이지위치 기준으로 검토해 "
                "상위 챕터(1) / 소제목(2) / 세부항목(3) 계층을 정리하세요.\n"
                "예: '프랜시스 쉐퍼'(인물/대주제) -> 1, 이어지는 '밀려서 선 무대'(일화/소주제) -> 2.\n"
                "첫 항목은 level 1, 직전보다 +2 이상 건너뛰기 금지(1->3 금지).\n"
                '반드시 JSON 배열만 출력: [{"id": 0, "level": 1}, ...]\n\n'
                + "\n".join(lines)
            )
            body = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out_text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            parsed = _extract_json_array(out_text)
            if parsed:
                valid_ids = {e["id"] for e in c_entries}
                for item in parsed:
                    if isinstance(item, dict) and item.get("id") in valid_ids:
                        try:
                            updated[item["id"]] = max(1, min(3, int(item.get("level", updated[item["id"]]))))
                        except Exception:
                            pass

        result = _enforce_toc_tree(updated)
        changed = sum(1 for a, b in zip(stage1_levels, result) if a != b)
        print(f"✅ Gemini 목차 검토 완료: {changed}개 제목 수준 조정됨")
        return result
    except Exception as exc:
        print(f"⚠️ Gemini 목차 검토 실패 → 1차 시각적+규칙 결과 유지: {exc}")
        return stage1_levels


_KO_PARTICLE_START_RE = re.compile(
    r"^(고|며|면|서|지만|는데|은데|는데도|니다|습니다|ㅂ니다|신다|한다|된다|이다|었다|았다|였다|은|는|이|가|을|를|의|에|에서|에게|로|으로|와|과|도|만|까지|부터|처럼|보다|라고|다고|다고도|이며|이고)"
)
_VIEWER_FOOTER_RE = re.compile(r"^\s*[ⓘiI1l]?\s*\d{1,3}\s*%\s*/.*$")
_STANDALONE_PAGENUM_RE = re.compile(r"^\s*[-·|/\[\]()\d\s]{1,10}\s*$")
_SENTENCE_END_RE = re.compile(r'[.?!…"\'”’)\]:;]\s*$')
_HANGUL_END_RE = re.compile(r"[가-힣]$")
_HANGUL_START_RE = re.compile(r"^[가-힣]")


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


def _is_structural_md_line(line: str) -> bool:
    return bool(re.match(r"^(#{1,6}\s|>\s?|[-*+]\s|\d+[.)]\s|\||!\[|```|~~~)", line.lstrip()))


def clean_korean_markdown(
    per_page_md: List[str],
    precomputed_heading_levels: Optional[List[int]] = None,
    use_kiwi: bool = True,
) -> str:
    kiwi = None
    if use_kiwi:
        try:
            from kiwipiepy import Kiwi
            kiwi = Kiwi()
            print("✨ kiwipiepy 한국어 형태소 띄어쓰기/줄바꿈 보정 실행 중...")
        except Exception as exc:
            print(f"ℹ️ kiwipiepy 미사용 (규칙 보정): {exc}")

    blocks: List[Tuple[str, str]] = []
    for page_md in per_page_md:
        if not page_md:
            continue
        lines = page_md.splitlines()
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
            if _STANDALONE_PAGENUM_RE.match(stripped) and not re.match(r"^\d+[.)]\s", stripped):
                continue
            if _is_structural_md_line(raw_line):
                flush_para()
                blocks.append(("struct", stripped))
            else:
                cur_para.append(stripped)
        flush_para()

    # Join sentences split across page boundaries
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

    # Apply unified heading levels
    heading_line_re = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
    h_indices = []
    h_titles = []
    for i, (kind, text) in enumerate(merged_blocks):
        if kind != "struct":
            continue
        mh = heading_line_re.match(text.strip())
        if mh:
            t = re.sub(r"[*_`]+", "", mh.group(2)).strip()
            if len(t) >= 2:
                h_indices.append(i)
                h_titles.append(t)

    if precomputed_heading_levels and len(precomputed_heading_levels) == len(h_indices):
        # Support level == 0 (demote false-positive headings to normal paragraph text)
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

    final_parts: List[str] = []
    for kind, text in merged_blocks:
        if kind == "para" and kiwi is not None:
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
      margin: 0.8em 5%;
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

    has_h1 = bool(re.search(r"^#\s+", clean_md, flags=re.MULTILINE))
    split_pattern = r"(?=^#\s+)" if has_h1 else r"(?=^##\s+)"
    raw_sections = [s.strip() for s in re.split(split_pattern, clean_md, flags=re.MULTILINE) if s.strip()]
    if not raw_sections:
        raw_sections = [clean_md or "(텍스트 없음)"]

    chapters = []
    toc_entries = []

    for i, sec in enumerate(raw_sections):
        first_line = sec.splitlines()[0].strip() if sec else ""
        m_title = re.match(r"^#{1,3}\s+(.+)$", first_line)
        chap_title = re.sub(r"[*_`]+", "", m_title.group(1)).strip() if m_title else (
            "서문 / 앞부분" if i == 0 else f"섹션 {i + 1}"
        )

        body_html = md_lib.markdown(sec, extensions=["tables", "fenced_code"])
        chap_file = f"chap_{i + 1:03d}.xhtml"

        sub_links = []
        sub_counter = 0

        def _inject_sub_id(match):
            nonlocal sub_counter
            tag = match.group(1)
            attrs = match.group(2) or ""
            inner_html = match.group(3)
            sub_counter += 1
            anchor_id = f"sub_{sub_counter}"
            plain_sub = html.unescape(re.sub(r"<[^>]+>", "", inner_html)).strip()
            if plain_sub:
                sub_links.append(
                    epub.Link(f"{chap_file}#{anchor_id}", plain_sub[:120], f"chap_{i + 1}_{anchor_id}")
                )
            return f'<{tag} id="{anchor_id}"{attrs}>{inner_html}</{tag}>'

        body_html = re.sub(
            r"<(h[23])([^>]*)>(.*?)</\1>",
            _inject_sub_id,
            body_html,
            flags=re.IGNORECASE | re.DOTALL,
        )

        chap = epub.EpubHtml(title=chap_title, file_name=chap_file, lang=lang)
        chap.content = (
            f"<html><head><title>{html.escape(chap_title)}</title></head>"
            f"<body>{body_html}</body></html>"
        )
        chap.add_item(style_item)
        book.add_item(chap)
        chapters.append(chap)

        chap_link = epub.Link(chap_file, chap_title, f"chap_{i + 1}")
        toc_entries.append((chap_link, sub_links) if sub_links else chap_link)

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
def _build_manual_toc_prompt(entries: List[Dict[str, Any]], stage1_levels: List[int]) -> str:
    lines = []
    for e, lv in zip(entries, stage1_levels):
        lh = float(e.get("line_h_ratio", 0.0))
        h_str = f"h={lh * 100:.1f}%" if lh > 0 else "h=?"
        pos_str = "top" if float(e.get("y_ratio", 0.5)) < 0.25 else "mid"
        lines.append(f'{e["id"]} | p.{e["page_num"]} | {h_str} | {pos_str} | L{lv} | {e["title"]}')

    return (
        "당신은 한국어 도서 편집자입니다.\n"
        "아래는 책에서 추출한 제목 후보 목록과 1차 계층(L1/L2/L3)입니다.\n"
        "형식: ID | 페이지 | 글자높이비율 | 페이지위치 | 1차수준 | 제목\n\n"
        "규칙:\n"
        "1. 책의 상식·문맥·글자높이·페이지위치를 종합해 수준을 정하세요.\n"
        "   - 1: 대제목 / 부 / 편 / 주요 인물·장 (예: '프랜시스 쉐퍼', 'IIB ...', '제1장 ...')\n"
        "   - 2: 소제목 / 하위 절 (예: '밀려서 선 무대', '1. 그리스도께서 ...')\n"
        "   - 3: 세부 항목 (예: '(1) ...', '1.2.3 ...')\n"
        "   - 0: 제목이 아닌 노이즈(본문 문장, 캡션, 인용구, 쪽번호 등 잘못 잡힌 항목 제거)\n"
        "2. 첫 번째 유효 항목은 level 1이어야 하며, 하위 수준은 직전보다 1단계 이상 건너뛰지 마세요(1->3 금지).\n"
        "3. 모든 ID를 빠짐없이 포함하고, **설명 없이 JSON 배열만** 출력하세요.\n"
        '예시: [{"id": 0, "level": 1}, {"id": 1, "level": 2}, {"id": 2, "level": 0}]\n\n'
        "제목 목록:\n"
        + "\n".join(lines)
    )


def _save_toc_review_bundle(
    book_dir: str,
    base: str,
    split_pdf: str,
    per_page_md: List[str],
    heading_entries: List[Dict[str, Any]],
    stage1_levels: List[int],
    current_levels: Optional[List[int]] = None,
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
    }
    tmp_meta = f"{meta_path}.tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False)
    os.replace(tmp_meta, meta_path)

    prompt_text = _build_manual_toc_prompt(heading_entries, eff_current)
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


def apply_level_list(book_dir: str, new_levels: List[int]) -> Dict[str, Any]:
    """
    Re-build <book>.md, <book>_structured.pdf, and <book>.epub in ~1-2 seconds from
    an ordered list of heading levels (0=remove, 1=L1, 2=L2, 3=L3) without re-running OCR.
    Also updates `current_levels` inside <book>_toc_meta.json.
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
    heading_entries: List[Dict[str, Any]] = meta["heading_entries"]
    stage1_levels: List[int] = meta["stage1_levels"]

    if len(new_levels) != len(heading_entries):
        raise ValueError(f"목차 수준 개수({len(new_levels)})가 제목 개수({len(heading_entries)})와 일치하지 않습니다.")

    final_levels = _normalize_levels_with_drops(new_levels)
    dropped = sum(1 for lv in final_levels if lv == 0)
    changed = sum(1 for a, b in zip(stage1_levels, final_levels) if a != b)

    final_toc = [
        [lv, e["title"][:120], e["page_num"]]
        for e, lv in zip(heading_entries, final_levels)
        if lv > 0
    ]

    print(f"✨ 목차 변경사항 반영 중: 수준 변경 {changed}개, 노이즈 제거 {dropped}개")

    clean_md = clean_korean_markdown(
        per_page_md,
        precomputed_heading_levels=final_levels,
        use_kiwi=True,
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
        book_dir, base, split_pdf, per_page_md, heading_entries, stage1_levels, current_levels=final_levels
    )

    print(f"🎉 [{base}] 목차 재조립 완료!")
    for k, v in outputs.items():
        print(f"   - {k.upper()}: {v}")
    return {"outputs": outputs, "levels": final_levels, "changed": changed, "dropped": dropped}


def apply_reviewed_toc(book_dir: str, reviewed_json_text: str) -> Dict[str, str]:
    """
    Re-build <book>.md, <book>_structured.pdf, and <book>.epub in ~1-2 seconds using
    the reviewed JSON array returned by Gemini (Shift+Alt+G) without re-running OCR!
    Supports level 0 to demote/remove false-positive headings.
    """
    parsed = _extract_json_array(reviewed_json_text)
    if not parsed:
        raise ValueError("클립보드/파일에서 올바른 JSON 배열([{...}])을 찾을 수 없습니다.")

    meta_path = _find_toc_meta_file(book_dir)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    heading_entries: List[Dict[str, Any]] = meta["heading_entries"]
    updated = list(meta.get("current_levels") or meta["stage1_levels"])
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
            applied_count += 1

    if applied_count == 0:
        raise ValueError("JSON에 유효한 id/level 항목이 하나도 없습니다.")

    res = apply_level_list(book_dir, updated)
    return res["outputs"]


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
            workers=workers,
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

    _emit("structure", 83.0, "목차 계층 분석 및 kiwipiepy 한국어 줄바꿈/띄어쓰기 보정 중...")
    heading_entries = _collect_heading_entries(per_page_md, headings_meta)
    stage1_levels = _assign_visual_heading_levels(heading_entries)
    final_levels = review_toc_with_gemini(
        heading_entries,
        stage1_levels,
        api_key=gemini_key,
        model=gemini_model,
    )
    if heading_entries:
        _, prompt_path = _save_toc_review_bundle(
            book_dir, base, split_pdf, per_page_md, heading_entries, stage1_levels, current_levels=final_levels
        )
        print(f"📝 제미나이 수동 목차 검토용 파일 저장됨: {prompt_path}")

    final_toc = [[lv, e["title"][:120], e["page_num"]] for e, lv in zip(heading_entries, final_levels) if lv > 0]

    clean_md = clean_korean_markdown(
        per_page_md,
        precomputed_heading_levels=final_levels,
        use_kiwi=True,
    )

    _emit("export", 91.0, "구조화 PDF · EPUB3 · Markdown 파일 생성 중...")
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
    parser.add_argument("--apply-toc-json", default="", help="Path to JSON file containing reviewed [{id, level}] array")
    args = parser.parse_args()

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
