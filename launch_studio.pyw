"""
Zero-console Windows launcher for Book OCR Studio.
Starts the local FastAPI server invisibly (no DOS window!) and opens the modern web app.
"""

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"
HEALTH_URL = f"{URL}/api/health"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _is_alive() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=1.2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _start_server() -> None:
    venv_pyw = os.path.join(SCRIPT_DIR, ".venv", "Scripts", "pythonw.exe")
    venv_py = os.path.join(SCRIPT_DIR, ".venv", "Scripts", "python.exe")
    exe = venv_pyw if os.path.isfile(venv_pyw) else (venv_py if os.path.isfile(venv_py) else sys.executable)

    log_path = os.path.join(SCRIPT_DIR, "server.log")
    log_f = open(log_path, "a", encoding="utf-8")

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS

    subprocess.Popen(
        [exe, "-m", "uvicorn", "server:app", "--host", HOST, "--port", str(PORT), "--log-level", "warning"],
        cwd=SCRIPT_DIR,
        stdout=log_f,
        stderr=log_f,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )


def main() -> None:
    if not _is_alive():
        _start_server()
        for _ in range(40):
            if _is_alive():
                break
            time.sleep(0.25)

    webbrowser.open(URL)


if __name__ == "__main__":
    main()
