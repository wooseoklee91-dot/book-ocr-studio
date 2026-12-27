"""
Native Windows PC Screen Auto-Capture for Book OCR Studio.
Works with ANY desktop e-book viewer (서울도서관 전자책뷰어 3.0, 교보eBook, 리디북스, etc.)
using zero extra pip dependencies (built-in ctypes, winsound + Pillow ImageGrab, numpy, pymupdf).
"""

import ctypes
import io
import os
import re
import shutil
import threading
import time
from ctypes import wintypes
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image, ImageGrab

if os.name == "nt":
    import winsound
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass

    user32 = ctypes.windll.user32
    dwmapi = ctypes.windll.dwmapi

    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_ABSOLUTE = 0x8000
    MOUSEEVENTF_VIRTUALDESK = 0x4000

    VK_SPACE = 0x20
    VK_NEXT = 0x22       # PageDown
    VK_RIGHT = 0x27      # ArrowRight
    VK_ESCAPE = 0x1B
    VK_F9 = 0x78

    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("u", _INPUT_UNION),
        ]
else:
    user32 = None
    dwmapi = None


SIG_W, SIG_H = 128, 72


def _sanitize_title(raw: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", (raw or "").strip())
    return cleaned or f"pc_capture_{int(time.time())}"


def _beep(kind: str = "start") -> None:
    if os.name != "nt":
        return
    try:
        if kind == "start":
            winsound.MessageBeep(winsound.MB_OK)
        elif kind == "done":
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        else:
            winsound.MessageBeep(winsound.MB_ICONHAND)
    except Exception:
        pass


def get_foreground_window_info() -> Tuple[int, str, Tuple[int, int, int, int]]:
    """Return (hwnd, title, (left, top, right, bottom)) of the active foreground window."""
    if os.name != "nt":
        return 0, "", (0, 0, 1920, 1080)

    hwnd = int(user32.GetForegroundWindow())
    if not hwnd:
        return 0, "", (0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))

    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.strip()

    rect = wintypes.RECT()
    res = dwmapi.DwmGetWindowAttribute(
        hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
    )
    if res != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(rect))

    return hwnd, title, (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def is_stop_hotkey_pressed() -> bool:
    if os.name != "nt":
        return False
    return bool((user32.GetAsyncKeyState(VK_F9) & 0x8000) or (user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000))


def _send_vk(vk: int, extended: bool = False) -> None:
    if os.name != "nt":
        return
    flags_down = KEYEVENTF_EXTENDEDKEY if extended else 0
    flags_up = flags_down | KEYEVENTF_KEYUP
    inputs = (INPUT * 2)()
    inputs[0].type = INPUT_KEYBOARD
    inputs[0].u.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags_down, time=0, dwExtraInfo=0)
    inputs[1].type = INPUT_KEYBOARD
    inputs[1].u.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags_up, time=0, dwExtraInfo=0)
    user32.SendInput(2, ctypes.byref(inputs), ctypes.sizeof(INPUT))


def _click_screen_point(px: int, py: int) -> None:
    if os.name != "nt":
        return
    vx = user32.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
    vy = user32.GetSystemMetrics(77)   # SM_YVIRTUALSCREEN
    vw = max(1, user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
    vh = max(1, user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN

    ax = int((px - vx) * 65535 / max(1, vw - 1))
    ay = int((py - vy) * 65535 / max(1, vh - 1))
    ax = max(0, min(65535, ax))
    ay = max(0, min(65535, ay))

    base_flags = MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    inputs = (INPUT * 3)()
    inputs[0].type = INPUT_MOUSE
    inputs[0].u.mi = MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=MOUSEEVENTF_MOVE | base_flags, time=0, dwExtraInfo=0)
    inputs[1].type = INPUT_MOUSE
    inputs[1].u.mi = MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=MOUSEEVENTF_LEFTDOWN | base_flags, time=0, dwExtraInfo=0)
    inputs[2].type = INPUT_MOUSE
    inputs[2].u.mi = MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=MOUSEEVENTF_LEFTUP | base_flags, time=0, dwExtraInfo=0)
    user32.SendInput(3, ctypes.byref(inputs), ctypes.sizeof(INPUT))


def send_page_turn(turn_mode: str, bbox: Tuple[int, int, int, int]) -> None:
    """Trigger the next page using genuine Windows hardware SendInput events."""
    if turn_mode == "pagedown":
        _send_vk(VK_NEXT, extended=True)
    elif turn_mode == "space":
        _send_vk(VK_SPACE, extended=False)
    elif turn_mode == "click_right":
        left, top, right, bottom = bbox
        cx = max(left + 10, right - 45)
        cy = (top + bottom) // 2
        _click_screen_point(cx, cy)
    else:
        _send_vk(VK_RIGHT, extended=True)


def _compute_sig(img: Image.Image) -> np.ndarray:
    small = img.convert("L").resize((SIG_W, SIG_H), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float32)


def _sig_diff_pct(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.abs(sig_a - sig_b).mean() / 255.0 * 100.0)


def _is_black_drm_frame(img: Image.Image, threshold: float = 3.0) -> bool:
    arr = np.asarray(img.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.float32)
    return float(arr.mean()) < threshold


def _grab_region(bbox: Optional[Tuple[int, int, int, int]]) -> Image.Image:
    if bbox is not None:
        return ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
    return ImageGrab.grab().convert("RGB")


def _save_jpegs_to_pdf(jpeg_paths: List[str], out_pdf_path: str, append: bool = False) -> int:
    """Bundle captured JPEG frames into a clean 150-DPI-normalized PDF (no upscaling bloat)."""
    if not jpeg_paths:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf_path)), exist_ok=True)

    if append and os.path.isfile(out_pdf_path):
        doc = pymupdf.open(out_pdf_path)
    else:
        doc = pymupdf.open()

    try:
        for jp in jpeg_paths:
            with open(jp, "rb") as f:
                raw = f.read()
            with Image.open(io.BytesIO(raw)) as im:
                iw, ih = im.size
            w_pt = iw * 72.0 / 150.0
            h_pt = ih * 72.0 / 150.0
            page = doc.new_page(width=w_pt, height=h_pt)
            page.insert_image(pymupdf.Rect(0, 0, w_pt, h_pt), stream=raw)

        tmp_path = f"{out_pdf_path}.tmp"
        doc.save(tmp_path, garbage=3, deflate=True)
        total = len(doc)
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)

    os.replace(tmp_path, out_pdf_path)
    return total


class PCCaptureManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {
            "running": False,
            "phase": "idle",  # idle | countdown | capturing | saving | done | error
            "countdown": 0,
            "page_count": 0,
            "book_name": "",
            "window_title": "",
            "message": "대기 중",
            "auto_ocr_started": False,
            "updated_at": time.time(),
        }

    def _set_state(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)
            self._state["updated_at"] = time.time()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            if self._state["running"]:
                self._state["message"] = "중지 요청됨 — 현재까지 캡처한 페이지를 PDF로 저장합니다..."
            return dict(self._state)

    def start(
        self,
        output_root: str,
        config: Dict[str, Any],
        on_complete_cb: Optional[Callable[[str, str, int], None]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("이미 PC 화면 캡처가 실행 중입니다.")
            self._stop_event.clear()
            self._state = {
                "running": True,
                "phase": "countdown",
                "countdown": max(1, int(config.get("countdown_sec", 5))),
                "page_count": 0,
                "book_name": (config.get("book_title") or "").strip(),
                "window_title": "",
                "message": "캡처할 뷰어 창을 클릭해 활성화하세요!",
                "auto_ocr_started": False,
                "updated_at": time.time(),
            }

        th = threading.Thread(
            target=self._run,
            args=(output_root, config, on_complete_cb),
            daemon=True,
            name="pc-capture",
        )
        self._thread = th
        th.start()
        return self.get_status()

    def _run(
        self,
        output_root: str,
        config: Dict[str, Any],
        on_complete_cb: Optional[Callable[[str, str, int], None]],
    ) -> None:
        target_mode = config.get("target_mode") or "active_window"
        turn_mode = config.get("turn_mode") or "right"
        countdown_sec = max(1, min(30, int(config.get("countdown_sec", 5))))
        no_change_sec = max(2.0, min(60.0, float(config.get("no_change_timeout_sec", 5))))
        max_pages = max(0, int(config.get("max_pages", 0)))
        auto_ocr = bool(config.get("auto_ocr", True))
        append_existing = bool(config.get("append", False))
        jpeg_quality = 85

        temp_dir = ""
        saved_jpegs: List[str] = []
        book_name = ""

        try:
            # 1) Countdown so user can focus the target viewer window
            for rem in range(countdown_sec, 0, -1):
                if self._stop_event.is_set() or is_stop_hotkey_pressed():
                    self._set_state(running=False, phase="idle", countdown=0, message="캡처가 취소되었습니다.")
                    return
                self._set_state(
                    phase="countdown",
                    countdown=rem,
                    message=f"{rem}초 후 시작 — 캡처할 뷰어 창을 맨 앞으로 놓으세요 (F9/Esc 취소)",
                )
                time.sleep(1.0)

            # 2) Lock target region & title
            hwnd, win_title, win_bbox = get_foreground_window_info()
            if target_mode == "fullscreen":
                bbox = None
            else:
                left, top, right, bottom = win_bbox
                if (right - left) < 200 or (bottom - top) < 200:
                    bbox = None
                else:
                    bbox = (left, top, right, bottom)

            raw_book = (config.get("book_title") or "").strip() or win_title or f"pc_capture_{int(time.time())}"
            book_name = _sanitize_title(raw_book)
            book_dir = os.path.join(output_root, book_name)
            temp_dir = os.path.join(book_dir, "_pc_cap")
            os.makedirs(temp_dir, exist_ok=True)

            _beep("start")
            self._set_state(
                phase="capturing",
                countdown=0,
                book_name=book_name,
                window_title=win_title,
                message=f"[{win_title or '전체 화면'}] 캡처 중... (F9 또는 Esc로 언제든 중지)",
            )

            # 3) Capture first frame + DRM all-black check
            first_img = _grab_region(bbox)
            if _is_black_drm_frame(first_img):
                _beep("error")
                self._set_state(
                    running=False,
                    phase="error",
                    message="화면이 검게 캡처되었습니다 — 이 앱이 화면 캡처 방지(DRM)를 적용한 상태입니다.",
                )
                return

            prev_sig = _compute_sig(first_img)
            p1 = os.path.join(temp_dir, "p_0001.jpg")
            first_img.save(p1, format="JPEG", quality=jpeg_quality, optimize=True)
            saved_jpegs.append(p1)
            self._set_state(page_count=1, message=f"1페이지 저장 완료 (F9/Esc 중지)")

            # 4) Turn -> wait render settle -> capture loop
            change_thresh = 0.40
            settle_thresh = 0.12
            stable_needed = 2
            max_wait_sec = 10.0

            while not self._stop_event.is_set():
                if is_stop_hotkey_pressed():
                    break
                if max_pages > 0 and len(saved_jpegs) >= max_pages:
                    break
                if target_mode == "active_window" and hwnd:
                    cur_hwnd, _, _ = get_foreground_window_info()
                    if cur_hwnd and cur_hwnd != hwnd:
                        self._set_state(message="다른 창으로 전환되어 캡처를 자동 종료합니다...")
                        break

                turn_bbox = bbox if bbox is not None else (0, 0, first_img.width, first_img.height)
                send_page_turn(turn_mode, turn_bbox)
                time.sleep(0.22)

                turn_t0 = time.time()
                changed = False
                stable_streak = 0
                last_poll_sig = prev_sig
                latest_img: Optional[Image.Image] = None
                latest_sig: Optional[np.ndarray] = None
                stop_no_change = False

                while not self._stop_event.is_set():
                    if is_stop_hotkey_pressed():
                        self._stop_event.set()
                        break

                    latest_img = _grab_region(bbox)
                    latest_sig = _compute_sig(latest_img)
                    diff_prev = _sig_diff_pct(latest_sig, prev_sig)
                    diff_last = _sig_diff_pct(latest_sig, last_poll_sig)

                    if not changed and diff_prev >= change_thresh:
                        changed = True
                        stable_streak = 0
                    elif changed:
                        if diff_last <= settle_thresh:
                            stable_streak += 1
                            if stable_streak >= stable_needed:
                                break
                        else:
                            stable_streak = 0
                    else:
                        if (time.time() - turn_t0) >= no_change_sec:
                            stop_no_change = True
                            break

                    last_poll_sig = latest_sig
                    if (time.time() - turn_t0) >= max_wait_sec:
                        if not changed:
                            stop_no_change = True
                        break
                    time.sleep(0.18)

                if self._stop_event.is_set() or stop_no_change:
                    break

                if latest_img is not None and latest_sig is not None:
                    if _sig_diff_pct(latest_sig, prev_sig) < change_thresh:
                        break
                    idx = len(saved_jpegs) + 1
                    jp = os.path.join(temp_dir, f"p_{idx:04d}.jpg")
                    latest_img.save(jp, format="JPEG", quality=jpeg_quality, optimize=True)
                    saved_jpegs.append(jp)
                    prev_sig = latest_sig
                    self._set_state(
                        page_count=idx,
                        message=f"{idx}페이지 캡처 완료 (F9/Esc로 중지)",
                    )

            # 5) Bundle into input.pdf
            if not saved_jpegs:
                self._set_state(running=False, phase="idle", message="저장된 페이지가 없습니다.")
                return

            self._set_state(phase="saving", message=f"캡처한 {len(saved_jpegs)}장을 PDF로 묶는 중...")
            input_pdf = os.path.join(output_root, book_name, "input.pdf")
            total_pages = _save_jpegs_to_pdf(saved_jpegs, input_pdf, append=append_existing)
            _beep("done")

            ocr_started = False
            if auto_ocr and on_complete_cb is not None and total_pages > 0:
                try:
                    on_complete_cb(book_name, input_pdf, total_pages)
                    ocr_started = True
                except Exception as exc:
                    self._set_state(
                        running=False,
                        phase="done",
                        book_name=book_name,
                        page_count=total_pages,
                        auto_ocr_started=False,
                        message=f"캡처 저장 완료({total_pages}장) — 자동 변환 시작 실패: {exc}",
                    )
                    return

            done_msg = (
                f"캡처 완료({total_pages}장) → PDF · EPUB · MD 자동 변환을 시작했습니다!"
                if ocr_started
                else f"캡처 완료: {total_pages}장 PDF 저장됨 ({book_name})"
            )
            self._set_state(
                running=False,
                phase="done",
                book_name=book_name,
                page_count=total_pages,
                auto_ocr_started=ocr_started,
                message=done_msg,
            )
        except Exception as exc:
            _beep("error")
            self._set_state(
                running=False,
                phase="error",
                message=f"캡처 오류: {exc}",
            )
        finally:
            if temp_dir and os.path.isdir(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)


manager = PCCaptureManager()
