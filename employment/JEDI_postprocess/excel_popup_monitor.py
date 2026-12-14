import argparse
import datetime as dt
import time
from pathlib import Path

import psutil
import win32con
import win32gui
import win32process


TARGET_PROCESS_NAMES = {"EXCEL.EXE", "python.exe", "pythonw.exe"}
TARGET_TITLES = {
    "Error",
    "Microsoft Excel",
    "Microsoft Visual Basic",
    "xlwings",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monitor and close blocking Excel-related popup dialogs.")
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    return parser


def append_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")


def get_window_process_name(hwnd: int) -> str:
    try:
        _thread_id, pid = win32process.GetWindowThreadProcessId(hwnd)
        return psutil.Process(pid).name()
    except Exception:
        return ""


def collect_window_text(hwnd: int) -> str:
    parts = []

    def callback(child_hwnd: int, _param: object) -> bool:
        text = win32gui.GetWindowText(child_hwnd).strip()
        if text:
            parts.append(text)
        return True

    try:
        win32gui.EnumChildWindows(hwnd, callback, None)
    except Exception:
        pass
    return " | ".join(dict.fromkeys(parts))


def is_target_popup(hwnd: int) -> bool:
    if not win32gui.IsWindowVisible(hwnd):
        return False
    title = win32gui.GetWindowText(hwnd).strip()
    if not title:
        return False
    process_name = get_window_process_name(hwnd)
    class_name = win32gui.GetClassName(hwnd)
    if process_name not in TARGET_PROCESS_NAMES:
        return False
    if title in TARGET_TITLES:
        return True
    if class_name == "#32770" and process_name == "EXCEL.EXE":
        return True
    return False


def close_popup(hwnd: int) -> None:
    try:
        win32gui.PostMessage(hwnd, win32con.WM_KEYDOWN, win32con.VK_RETURN, 0)
        win32gui.PostMessage(hwnd, win32con.WM_KEYUP, win32con.VK_RETURN, 0)
    except Exception:
        pass
    time.sleep(0.2)
    try:
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    except Exception:
        pass


def main() -> None:
    args = build_arg_parser().parse_args()
    seen = set()
    append_log(args.log_path, "excel_popup_monitor started")

    while True:
        found = []

        def callback(hwnd: int, _param: object) -> bool:
            if is_target_popup(hwnd):
                found.append(hwnd)
            return True

        win32gui.EnumWindows(callback, None)

        for hwnd in found:
            title = win32gui.GetWindowText(hwnd).strip()
            process_name = get_window_process_name(hwnd)
            body = collect_window_text(hwnd)
            signature = (title, process_name, body)
            if signature not in seen:
                seen.add(signature)
                append_log(args.log_path, f"popup detected: process={process_name} title={title!r} body={body!r}")
            close_popup(hwnd)
            append_log(args.log_path, f"popup handled: process={process_name} title={title!r}")

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
