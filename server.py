"""
Book OCR Studio — Local FastAPI Backend
Serves the modern web UI from ./web and runs local parallel OpenVINO RapidOCR jobs.
Also accepts direct PDF uploads from the Chrome extension (http://127.0.0.1:8765/api/upload).
"""

import json
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import local_pipeline as lp
import pc_capture

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(SCRIPT_DIR, "web")
OUTPUT_ROOT = os.path.join(os.path.expanduser("~"), "Downloads", "AutoOCR_Output")
os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(WEB_DIR, exist_ok=True)

lp.load_dotenv(os.path.join(SCRIPT_DIR, ".env"))

app = FastAPI(title="Book OCR Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_private_network_header(request, call_next):
    if request.method == "OPTIONS" and request.headers.get("access-control-request-private-network"):
        response = Response(status_code=204)
        response.headers["Access-Control-Allow-Origin"] = request.headers.get("origin") or "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = request.headers.get("access-control-request-headers") or "*"
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    path = request.url.path or ""
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response

# In-memory job tracker guarded by a lock
_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def _sanitize_book_name(raw_name: str) -> str:
    base = os.path.splitext(os.path.basename(raw_name))[0]
    for suffix in ("_image", "_split", "_structured"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", base).strip()
    return cleaned or f"book_{int(time.time())}"


def _book_dir(book_name: str) -> str:
    safe = os.path.basename(book_name)
    full = os.path.normpath(os.path.join(OUTPUT_ROOT, safe))
    if not full.startswith(os.path.normpath(OUTPUT_ROOT)):
        raise HTTPException(status_code=400, detail="잘못된 책 이름입니다.")
    return full


_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_GIT_COMMIT_CACHE: Optional[str] = None


def _get_git_commit(refresh: bool = False) -> str:
    global _GIT_COMMIT_CACHE
    if _GIT_COMMIT_CACHE is not None and not refresh:
        return _GIT_COMMIT_CACHE
    try:
        res = subprocess.run(
            ["git", "-C", SCRIPT_DIR, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=_NO_WINDOW,
        )
        if res.returncode == 0:
            _GIT_COMMIT_CACHE = res.stdout.strip()
            return _GIT_COMMIT_CACHE
    except Exception:
        pass
    _GIT_COMMIT_CACHE = "local"
    return _GIT_COMMIT_CACHE


def _get_openvino_devices() -> List[str]:
    try:
        import openvino as ov
        return list(ov.Core().available_devices)
    except Exception:
        return ["CPU"]


def _file_info(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        return {"exists": True, "size": os.path.getsize(path), "name": os.path.basename(path)}
    return {"exists": False, "size": 0, "name": os.path.basename(path)}


def _read_book_summary(name: str) -> Optional[Dict[str, Any]]:
    bdir = os.path.join(OUTPUT_ROOT, name)
    if not os.path.isdir(bdir):
        return None

    split_pdf = os.path.join(bdir, f"{name}_split.pdf")
    struct_pdf = os.path.join(bdir, f"{name}_structured.pdf")
    epub_path = os.path.join(bdir, f"{name}.epub")
    md_path = os.path.join(bdir, f"{name}.md")
    meta_path = os.path.join(bdir, f"{name}_toc_meta.json")
    input_pdf = os.path.join(bdir, "input.pdf")
    chunks_dir = os.path.join(bdir, "chunks")

    page_count = 0
    if os.path.isfile(split_pdf):
        try:
            with pymupdf.open(split_pdf) as d:
                page_count = len(d)
        except Exception:
            pass

    chunk_done = 0
    if os.path.isdir(chunks_dir):
        chunk_done = len([f for f in os.listdir(chunks_dir) if f.endswith(".json")])

    with _JOBS_LOCK:
        job = dict(_JOBS.get(name) or {})

    is_running = bool(job.get("running"))
    has_outputs = os.path.isfile(struct_pdf)
    if is_running:
        status = "running"
    elif job.get("stage") == "error":
        status = "error"
    elif has_outputs:
        status = "done"
    elif os.path.isfile(input_pdf) or os.path.isfile(split_pdf):
        status = "partial"
    else:
        status = "empty"

    mtime = os.path.getmtime(bdir)
    for p in (struct_pdf, epub_path, md_path, meta_path, split_pdf, input_pdf):
        if os.path.isfile(p):
            mtime = max(mtime, os.path.getmtime(p))

    return {
        "name": name,
        "status": status,
        "page_count": page_count,
        "chunk_done": chunk_done,
        "has_cover": os.path.isfile(split_pdf),
        "has_toc_meta": os.path.isfile(meta_path),
        "outputs": {
            "pdf": _file_info(struct_pdf),
            "epub": _file_info(epub_path),
            "md": _file_info(md_path),
            "split": _file_info(split_pdf),
        },
        "job": job or None,
        "updated_at": mtime,
    }


def _start_book_job(
    book_name: str,
    input_pdf_path: str,
    split_mode: str = "auto",
    workers: int = 8,
    chunk_pages: int = 20,
    backend: str = "auto",
    scan_mode: bool = False,
) -> None:
    def _runner() -> None:
        def _cb(ev: Dict[str, Any]) -> None:
            with _JOBS_LOCK:
                cur = _JOBS.setdefault(book_name, {})
                cur.update(ev)
                cur["running"] = ev.get("stage") not in ("done", "error")
                cur["updated_at"] = time.time()

        try:
            lp.process_book(
                input_pdf_path=input_pdf_path,
                output_dir=OUTPUT_ROOT,
                workers=workers,
                chunk_pages=chunk_pages,
                backend=backend,
                split_mode=split_mode,
                skip_blank=True,
                resume=True,
                gemini_key=os.environ.get("GEMINI_API_KEY", ""),
                gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
                scan_mode=scan_mode,
                book_name=book_name,
                progress_cb=_cb,
            )
            with _JOBS_LOCK:
                _JOBS[book_name].update({"running": False, "stage": "done", "percent": 100.0})
        except Exception as exc:
            with _JOBS_LOCK:
                _JOBS[book_name] = {
                    "running": False,
                    "stage": "error",
                    "percent": 0.0,
                    "message": str(exc),
                    "updated_at": time.time(),
                }

    with _JOBS_LOCK:
        _JOBS[book_name] = {
            "running": True,
            "stage": "split",
            "percent": 0.0,
            "done": 0,
            "total": 0,
            "speed": 0.0,
            "message": "작업 대기 중...",
            "started_at": time.time(),
            "updated_at": time.time(),
        }

    th = threading.Thread(target=_runner, daemon=True, name=f"ocr-{book_name}")
    th.start()


class TocUpdatePayload(BaseModel):
    levels: Optional[List[int]] = None
    titles: Optional[List[str]] = None
    reviewed_json: Optional[str] = None


class SettingsPayload(BaseModel):
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None


def _save_env_vars(updates: Dict[str, str]) -> None:
    env_path = os.path.join(SCRIPT_DIR, ".env")
    lines: List[str] = []
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    remaining = dict(updates)
    new_lines: List[str] = []
    for ln in lines:
        stripped = ln.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                new_lines.append(f"{k}={remaining.pop(k)}")
                continue
        new_lines.append(ln)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")
    for k, v in updates.items():
        os.environ[k] = v


def _mask_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "****"
    return f"{k[:4]}...{k[-4:]}"


class ResumePayload(BaseModel):
    split_mode: str = "auto"
    workers: int = 8
    chunk_pages: int = 20
    backend: str = "auto"
    scan_mode: bool = False


class PCCaptureStartPayload(BaseModel):
    book_title: str = ""
    target_mode: str = "active_window"
    turn_mode: str = "right"
    countdown_sec: int = 5
    no_change_timeout_sec: float = 5.0
    max_pages: int = 0
    auto_ocr: bool = True
    split_mode: str = "auto"
    workers: int = 8
    chunk_pages: int = 20
    scan_mode: bool = False


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return {
        "ok": True,
        "app": "Book OCR Studio",
        "cpu_threads": os.cpu_count() or 4,
        "default_workers": min(8, max(2, (os.cpu_count() or 4) // 2)),
        "openvino_devices": _get_openvino_devices(),
        "output_root": OUTPUT_ROOT,
        "git_commit": _get_git_commit(),
    }


@app.get("/api/settings")
def api_get_settings() -> Dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    return {
        "has_gemini_key": bool(key),
        "gemini_key_masked": _mask_key(key),
        "gemini_model": model,
    }


@app.post("/api/settings")
def api_save_settings(payload: SettingsPayload) -> Dict[str, Any]:
    updates: Dict[str, str] = {}
    if payload.gemini_api_key is not None:
        updates["GEMINI_API_KEY"] = payload.gemini_api_key.strip()
    if payload.gemini_model is not None and payload.gemini_model.strip():
        updates["GEMINI_MODEL"] = payload.gemini_model.strip()
    if updates:
        _save_env_vars(updates)
    return api_get_settings()


@app.get("/api/books")
def api_list_books() -> Dict[str, Any]:
    items = []
    if os.path.isdir(OUTPUT_ROOT):
        for name in os.listdir(OUTPUT_ROOT):
            summary = _read_book_summary(name)
            if summary:
                items.append(summary)
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return {"books": items, "output_root": OUTPUT_ROOT}


@app.post("/api/upload")
async def api_upload(
    file: Optional[UploadFile] = File(None),
    files: Optional[List[UploadFile]] = File(None),
    split_mode: str = Form("auto"),
    workers: int = Form(0),
    chunk_pages: int = Form(20),
    backend: str = Form("auto"),
    scan_mode: bool = Form(False),
    book_title: str = Form(""),
) -> Dict[str, Any]:
    uploads: List[UploadFile] = []
    if file is not None and file.filename:
        uploads.append(file)
    for uf in (files or []):
        if uf is not None and uf.filename:
            uploads.append(uf)

    if not uploads:
        raise HTTPException(status_code=400, detail="PDF 또는 이미지 파일을 선택해 주세요.")

    exts = [os.path.splitext(uf.filename or "")[1].lower() for uf in uploads]
    all_pdf = all(e == ".pdf" for e in exts)
    all_img = all(e in lp.IMAGE_EXTS for e in exts)

    if not all_pdf and not all_img:
        raise HTTPException(
            status_code=400,
            detail="PDF 파일 1개 또는 이미지 파일(.jpg/.jpeg/.png/.webp) 묶음만 업로드할 수 있습니다.",
        )

    if all_pdf:
        if len(uploads) > 1:
            raise HTTPException(status_code=400, detail="PDF는 책 한 권씩 업로드해 주세요.")
        raw_title = book_title.strip() or (uploads[0].filename or "book.pdf")
        book_name = _sanitize_book_name(raw_title)
        bdir = _book_dir(book_name)

        with _JOBS_LOCK:
            if (_JOBS.get(book_name) or {}).get("running"):
                raise HTTPException(status_code=409, detail="이미 변환 중인 책입니다.")

        os.makedirs(bdir, exist_ok=True)
        input_pdf = os.path.join(bdir, "input.pdf")
        with open(input_pdf, "wb") as out_f:
            shutil.copyfileobj(uploads[0].file, out_f)
        eff_scan_mode = bool(scan_mode)
    else:
        first_name = sorted([uf.filename or "scan.jpg" for uf in uploads], key=lp._natural_sort_key)[0]
        first_stem = os.path.splitext(os.path.basename(first_name))[0]
        default_stem = re.sub(r"[_\-\s]*\d+$", "", first_stem).strip() or first_stem
        raw_title = book_title.strip() or default_stem or f"scan_{int(time.time())}"
        book_name = _sanitize_book_name(raw_title)
        bdir = _book_dir(book_name)

        with _JOBS_LOCK:
            if (_JOBS.get(book_name) or {}).get("running"):
                raise HTTPException(status_code=409, detail="이미 변환 중인 책입니다.")

        os.makedirs(bdir, exist_ok=True)
        tmp_img_dir = os.path.join(bdir, "_upload_imgs")
        os.makedirs(tmp_img_dir, exist_ok=True)
        saved_imgs: List[str] = []
        input_pdf = os.path.join(bdir, "input.pdf")
        try:
            for idx, uf in enumerate(uploads):
                safe_fn = re.sub(r'[\\/:*?"<>|]+', "_", os.path.basename(uf.filename or f"page_{idx + 1}.jpg"))
                dst = os.path.join(tmp_img_dir, safe_fn)
                if os.path.exists(dst):
                    stem, ext = os.path.splitext(safe_fn)
                    dst = os.path.join(tmp_img_dir, f"{stem}_{idx + 1}{ext}")
                with open(dst, "wb") as out_f:
                    shutil.copyfileobj(uf.file, out_f)
                saved_imgs.append(dst)
            lp.images_to_pdf(saved_imgs, input_pdf)
        finally:
            shutil.rmtree(tmp_img_dir, ignore_errors=True)
        eff_scan_mode = bool(scan_mode or True)

    cpu_count = os.cpu_count() or 4
    eff_workers = workers if workers > 0 else min(8, max(2, cpu_count // 2))
    _start_book_job(
        book_name=book_name,
        input_pdf_path=input_pdf,
        split_mode=split_mode,
        workers=eff_workers,
        chunk_pages=max(5, int(chunk_pages or 20)),
        backend=backend,
        scan_mode=eff_scan_mode,
    )
    return {"ok": True, "book_name": book_name, "scan_mode": eff_scan_mode, "page_inputs": len(uploads)}


@app.get("/api/books/{book_name}")
def api_get_book(book_name: str) -> Dict[str, Any]:
    bdir = _book_dir(book_name)
    summary = _read_book_summary(os.path.basename(bdir))
    if not summary:
        raise HTTPException(status_code=404, detail="책을 찾을 수 없습니다.")

    meta_path = os.path.join(bdir, f"{summary['name']}_toc_meta.json")
    heading_entries: List[Dict[str, Any]] = []
    current_levels: List[int] = []
    stage1_levels: List[int] = []
    toc_prompt = ""
    printed_toc_pages: List[int] = []
    toc_source = "auto"

    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            heading_entries = meta.get("heading_entries") or []
            stage1_levels = meta.get("stage1_levels") or []
            current_levels = meta.get("current_levels") or stage1_levels
            printed_toc_pages = meta.get("printed_toc_pages") or []
            toc_source = meta.get("toc_source") or "auto"
            per_page_md = meta.get("per_page_md") or []
            printed_toc_text = meta.get("printed_toc_text") or ""
            toc_prompt = lp._build_manual_toc_prompt(
                heading_entries,
                current_levels,
                book_name=summary["name"],
                printed_toc_pages=printed_toc_pages,
                printed_toc_text=printed_toc_text,
                per_page_md=per_page_md,
            )
        except Exception:
            pass

    md_path = os.path.join(bdir, f"{summary['name']}.md")
    md_preview = ""
    if os.path.isfile(md_path):
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                md_preview = f.read(8000)
        except Exception:
            pass

    summary.update({
        "heading_entries": heading_entries,
        "stage1_levels": stage1_levels,
        "current_levels": current_levels,
        "toc_prompt": toc_prompt,
        "printed_toc_pages": printed_toc_pages,
        "toc_source": toc_source,
        "md_preview": md_preview,
        "book_dir": bdir,
    })
    return summary


@app.get("/api/books/{book_name}/cover")
def api_get_cover(book_name: str):
    bdir = _book_dir(book_name)
    name = os.path.basename(bdir)
    thumb_path = os.path.join(bdir, "cover_thumb.jpg")
    split_pdf = os.path.join(bdir, f"{name}_split.pdf")

    if not os.path.isfile(thumb_path):
        if not os.path.isfile(split_pdf):
            raise HTTPException(status_code=404, detail="표지 없음")
        try:
            with pymupdf.open(split_pdf) as d:
                if len(d) == 0:
                    raise HTTPException(status_code=404, detail="표지 없음")
                pix = d[0].get_pixmap(dpi=80, colorspace=pymupdf.csRGB, alpha=False)
                with open(thumb_path, "wb") as f:
                    f.write(pix.tobytes("jpeg", jpg_quality=82))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    return FileResponse(thumb_path, media_type="image/jpeg")


@app.post("/api/books/{book_name}/toc")
def api_update_toc(book_name: str, payload: TocUpdatePayload) -> Dict[str, Any]:
    bdir = _book_dir(book_name)
    if not os.path.isdir(bdir):
        raise HTTPException(status_code=404, detail="책을 찾을 수 없습니다.")

    with _JOBS_LOCK:
        if (_JOBS.get(os.path.basename(bdir)) or {}).get("running"):
            raise HTTPException(status_code=409, detail="변환 작업이 끝난 뒤 목차를 수정할 수 있습니다.")

    try:
        if payload.reviewed_json and payload.reviewed_json.strip():
            lp.apply_reviewed_toc(bdir, payload.reviewed_json)
        elif payload.levels is not None:
            lp.apply_level_list(bdir, payload.levels, titles=payload.titles)
        else:
            raise HTTPException(status_code=400, detail="levels 또는 reviewed_json 중 하나를 보내 주세요.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return api_get_book(book_name)


@app.post("/api/books/{book_name}/ai-toc")
def api_ai_toc(book_name: str) -> Dict[str, Any]:
    bdir = _book_dir(book_name)
    if not os.path.isdir(bdir):
        raise HTTPException(status_code=404, detail="책을 찾을 수 없습니다.")

    with _JOBS_LOCK:
        if (_JOBS.get(os.path.basename(bdir)) or {}).get("running"):
            raise HTTPException(status_code=409, detail="변환 작업이 끝난 뒤 AI 목차 재구성을 실행할 수 있습니다.")

    try:
        lp.reprocess_book_structure(
            bdir,
            gemini_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return api_get_book(book_name)


@app.post("/api/books/{book_name}/resume")
def api_resume_book(book_name: str, payload: ResumePayload) -> Dict[str, Any]:
    bdir = _book_dir(book_name)
    name = os.path.basename(bdir)
    if not os.path.isdir(bdir):
        raise HTTPException(status_code=404, detail="책을 찾을 수 없습니다.")

    with _JOBS_LOCK:
        if (_JOBS.get(name) or {}).get("running"):
            return {"ok": False, "message": "이미 실행 중입니다."}

    input_pdf = os.path.join(bdir, "input.pdf")
    split_pdf = os.path.join(bdir, f"{name}_split.pdf")
    target_pdf = input_pdf if os.path.isfile(input_pdf) else (split_pdf if os.path.isfile(split_pdf) else None)
    if not target_pdf:
        raise HTTPException(status_code=404, detail="재개할 PDF 파일이 없습니다.")

    cpu_count = os.cpu_count() or 4
    eff_workers = payload.workers if payload.workers > 0 else min(8, max(2, cpu_count // 2))
    _start_book_job(
        book_name=name,
        input_pdf_path=target_pdf,
        split_mode=payload.split_mode,
        workers=eff_workers,
        chunk_pages=max(5, int(payload.chunk_pages or 20)),
        backend=payload.backend,
        scan_mode=payload.scan_mode,
    )
    return {"ok": True, "book_name": name}


@app.post("/api/books/{book_name}/open-folder")
def api_open_folder(book_name: str) -> Dict[str, Any]:
    bdir = _book_dir(book_name)
    if not os.path.isdir(bdir):
        raise HTTPException(status_code=404, detail="폴더가 없습니다.")
    if os.name == "nt":
        os.startfile(bdir)
    return {"ok": True, "path": bdir}


@app.get("/api/books/{book_name}/download/{kind}")
def api_download(book_name: str, kind: str):
    bdir = _book_dir(book_name)
    name = os.path.basename(bdir)
    mapping = {
        "pdf": (f"{name}_structured.pdf", "application/pdf"),
        "epub": (f"{name}.epub", "application/epub+zip"),
        "md": (f"{name}.md", "text/markdown; charset=utf-8"),
        "split": (f"{name}_split.pdf", "application/pdf"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=400, detail="지원하지 않는 파일 형식입니다.")
    filename, media_type = mapping[kind]
    full_path = os.path.join(bdir, filename)
    if not os.path.isfile(full_path):
        raise HTTPException(status_code=404, detail="파일이 아직 생성되지 않았습니다.")
    return FileResponse(full_path, media_type=media_type, filename=filename)


@app.delete("/api/books/{book_name}")
def api_delete_book(book_name: str) -> Dict[str, Any]:
    bdir = _book_dir(book_name)
    name = os.path.basename(bdir)
    with _JOBS_LOCK:
        if (_JOBS.get(name) or {}).get("running"):
            raise HTTPException(status_code=409, detail="변환 중인 책은 삭제할 수 없습니다.")
        _JOBS.pop(name, None)
    if os.path.isdir(bdir):
        shutil.rmtree(bdir, ignore_errors=True)
    return {"ok": True}


@app.get("/api/pc-capture/status")
def api_pc_capture_status() -> Dict[str, Any]:
    return pc_capture.manager.get_status()


@app.post("/api/pc-capture/start")
def api_pc_capture_start(payload: PCCaptureStartPayload) -> Dict[str, Any]:
    cpu_count = os.cpu_count() or 4
    eff_workers = payload.workers if payload.workers > 0 else min(8, max(2, cpu_count // 2))

    def _on_complete(book_name: str, input_pdf: str, page_count: int) -> None:
        if payload.auto_ocr and page_count > 0:
            _start_book_job(
                book_name=book_name,
                input_pdf_path=input_pdf,
                split_mode=payload.split_mode,
                workers=eff_workers,
                chunk_pages=max(5, int(payload.chunk_pages or 20)),
                backend="auto",
                scan_mode=payload.scan_mode,
            )

    try:
        status = pc_capture.manager.start(
            output_root=OUTPUT_ROOT,
            config=payload.model_dump(),
            on_complete_cb=_on_complete if payload.auto_ocr else None,
        )
        return {"ok": True, "status": status}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/pc-capture/stop")
def api_pc_capture_stop() -> Dict[str, Any]:
    return {"ok": True, "status": pc_capture.manager.stop()}


@app.post("/api/git-pull")
def api_git_pull() -> Dict[str, Any]:
    if not os.path.isdir(os.path.join(SCRIPT_DIR, ".git")):
        return {"ok": False, "message": "Git 저장소가 연결되어 있지 않습니다."}
    try:
        res = subprocess.run(
            ["git", "-C", SCRIPT_DIR, "pull", "--ff-only"],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=_NO_WINDOW,
        )
        msg = (res.stdout or res.stderr or "").strip()
        return {
            "ok": res.returncode == 0,
            "message": msg or "완료",
            "git_commit": _get_git_commit(refresh=True),
        }
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


# Serve static frontend
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
