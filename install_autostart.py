"""
Registers Book OCR Studio for seamless one-click launching from Fourons Hub and Chrome extension:
  1. Windows Startup shortcut (silent hidden server on login, no admin needed)
  2. HKCU bookocr:// URL protocol handler (no admin needed)
  3. Refreshes Desktop shortcut icon if present
"""

import os
import subprocess
import sys

if os.name == "nt":
    import winreg

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHONW = os.path.join(SCRIPT_DIR, ".venv", "Scripts", "pythonw.exe")
if not os.path.isfile(PYTHONW):
    PYTHONW = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
if not os.path.isfile(PYTHONW):
    PYTHONW = sys.executable

LAUNCHER = os.path.join(SCRIPT_DIR, "launch_studio.pyw")
ICON_PATH = os.path.join(SCRIPT_DIR, "web", "app.ico")


def _ps_quote(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _create_shortcut(lnk_path: str, target: str, args: str, work_dir: str, icon: str, desc: str) -> None:
    os.makedirs(os.path.dirname(lnk_path), exist_ok=True)
    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut({_ps_quote(lnk_path)}); "
        f"$sc.TargetPath = {_ps_quote(target)}; "
        f"$sc.Arguments = {_ps_quote(args)}; "
        f"$sc.WorkingDirectory = {_ps_quote(work_dir)}; "
        f"$sc.IconLocation = {_ps_quote(icon)}; "
        f"$sc.Description = {_ps_quote(desc)}; "
        "$sc.WindowStyle = 7; "
        "$sc.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        check=True,
    )


def register_protocol() -> None:
    base_key = r"Software\Classes\bookocr"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base_key) as k:
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "URL:Book OCR Studio Protocol")
        winreg.SetValueEx(k, "URL Protocol", 0, winreg.REG_SZ, "")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base_key + r"\DefaultIcon") as k:
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, f'"{ICON_PATH}",0')
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, base_key + r"\shell\open\command") as k:
        cmd = f'"{PYTHONW}" "{LAUNCHER}" "%1"'
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, cmd)


def install() -> None:
    if os.name != "nt":
        raise RuntimeError("Windows 전용 설치 스크립트입니다.")

    appdata = os.environ.get("APPDATA", "")
    startup_dir = os.path.join(appdata, "Microsoft", "Windows", "Start Menu", "Programs", "Startup")
    startup_lnk = os.path.join(startup_dir, "Book OCR Studio Server.lnk")
    _create_shortcut(
        lnk_path=startup_lnk,
        target=PYTHONW,
        args=f'"{LAUNCHER}" --silent',
        work_dir=SCRIPT_DIR,
        icon=ICON_PATH,
        desc="Book OCR Studio local server (silent autostart)",
    )
    print(f"OK startup shortcut: {startup_lnk}")

    register_protocol()
    print(r"OK protocol registered: HKCU\Software\Classes\bookocr")

    desktop_candidates = [
        os.path.join(os.path.expanduser("~"), "OneDrive", "바탕 화면", "Book OCR Studio.lnk"),
        os.path.join(os.path.expanduser("~"), "Desktop", "Book OCR Studio.lnk"),
    ]
    for desk_lnk in desktop_candidates:
        if os.path.isfile(desk_lnk):
            _create_shortcut(
                lnk_path=desk_lnk,
                target=PYTHONW,
                args=f'"{LAUNCHER}"',
                work_dir=SCRIPT_DIR,
                icon=ICON_PATH,
                desc="Book OCR Studio",
            )
            print(f"OK refreshed desktop shortcut: {desk_lnk}")


if __name__ == "__main__":
    install()
