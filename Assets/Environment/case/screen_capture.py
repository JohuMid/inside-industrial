# -*- coding: utf-8 -*-
"""
独立屏幕截图工具（不依赖 Godot）
============================================================
运行后托盘常驻，玩游戏时按全局热键即可把当前屏幕压缩成 JXL / AVIF，
直接落盘到输出目录（默认 Assets/Environment/case），仅作参考素材，
不会被任何程序加载。

- 系统级热键（RegisterHotKey）：F9=JXL，F10=AVIF（可在 config.json 改）
- 托盘右键菜单：手动截图 / 打开目录 / 退出
- 配置文件：与本脚本同目录的 config.json
"""
import os
import sys
import json
import ctypes
import threading
import traceback
import datetime
from ctypes import wintypes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "screen_capture.log")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
PID_PATH = os.path.join(BASE_DIR, "screen_capture.pid")


# =========================================================
# 日志（pythonw 无控制台，写文件）
# =========================================================

def log(msg: str) -> None:
    line = "[%s] %s\n" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


# =========================================================
# 配置
# =========================================================

DEFAULT_CONFIG = {
    "output_dir": "D:/front_end/godot/inside-industrial/Assets/Environment/case",
    "hotkey_jxl": "F9",
    "hotkey_avif": "F10",
    "jxl": {"quality": 60, "speed": 7},
    "avif": {"quality": 55, "speed": 6},
    "notify": True,
    "monitor": 1,  # 1 = 主显示器；0 = 全部显示器拼接
}

CONFIG = dict(DEFAULT_CONFIG)


def load_config() -> None:
    global CONFIG
    if not os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, ensure_ascii=False, indent=2)
        log("Generated default config.json")
        return
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            user = json.load(f)
        CONFIG.update(user)
        log("Config loaded")
    except Exception as exc:
        log("Config read failed, using defaults: %r" % exc)


# =========================================================
# 热键解析（"F9" / "Ctrl+F9" / "Alt+Shift+S"）
# =========================================================

VK_MAP = {}
for _i in range(1, 13):
    VK_MAP["F%d" % _i] = 0x70 + _i - 1
for _c in range(ord("A"), ord("Z") + 1):
    VK_MAP[chr(_c)] = _c
for _d in range(10):
    VK_MAP[str(_d)] = 0x30 + _d
VK_MAP.update({
    "SPACE": 0x20, "ESC": 0x1B, "ENTER": 0x0D, "TAB": 0x09,
    "INS": 0x2D, "DEL": 0x2E, "HOME": 0x24, "END": 0x23,
})

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
MOD_MAP = {"ALT": MOD_ALT, "CTRL": MOD_CONTROL, "SHIFT": MOD_SHIFT}

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def parse_hotkey(text: str):
    mods = 0
    vk = None
    for part in text.upper().split("+"):
        part = part.strip()
        if part in MOD_MAP:
            mods |= MOD_MAP[part]
        elif part in VK_MAP:
            vk = VK_MAP[part]
    if vk is None:
        return None
    return mods | MOD_NOREPEAT, vk


# =========================================================
# 截图 + 编码
# =========================================================

def do_capture(fmt: str) -> None:
    try:
        import mss
        from PIL import Image

        if fmt == "avif":
            import pillow_avif  # noqa: F401
        else:
            import pillow_jxl  # noqa: F401

        with mss.mss() as sct:
            idx = int(CONFIG.get("monitor", 1))
            if idx >= len(sct.monitors):
                idx = 1
            monitor = sct.monitors[idx]
            shot = sct.grab(monitor)
            img = Image.frombytes("RGB", shot.size, shot.rgb)

        out_dir = CONFIG["output_dir"]
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        dst = os.path.join(out_dir, "shot_%s.%s" % (stamp, fmt))

        params = CONFIG.get(fmt, {})
        quality = int(params.get("quality", 55 if fmt == "avif" else 60))
        speed = int(params.get("speed", 6 if fmt == "avif" else 7))

        if fmt == "avif":
            img.save(dst, "AVIF", quality=quality, speed=speed)
        else:
            try:
                img.save(dst, "JXL", quality=quality, speed=speed)
            except TypeError:
                img.save(dst, "JXL", quality=quality)

        size = os.path.getsize(dst)
        msg = "Saved %s (%d KB)" % (os.path.basename(dst), size // 1024)
        log(msg)
        notify("Screenshot saved - %s" % fmt.upper(), msg)
    except Exception as exc:
        err = "Capture failed: %r\n%s" % (exc, traceback.format_exc())
        log(err)
        notify("Capture failed - %s" % fmt.upper(), str(exc))


# =========================================================
# 托盘
# =========================================================

ICON = None


def notify(title: str, message: str) -> None:
    if not CONFIG.get("notify", True) or ICON is None:
        return
    try:
        ICON.notify(message, title)
    except Exception:
        pass


def make_icon_image():
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((6, 16, 58, 50), radius=8, fill=(40, 44, 52, 255))
    d.rounded_rectangle((20, 10, 40, 20), radius=3, fill=(40, 44, 52, 255))
    d.ellipse((22, 22, 42, 44), outline=(235, 235, 235, 255), width=3)
    d.ellipse((28, 28, 36, 38), fill=(230, 90, 80, 255))
    return img


# =========================================================
# 全局热键线程（RegisterHotKey + 消息循环）
# =========================================================

HOTKEY_TID = None
HOTKEY_THREAD = None


def hotkey_loop():
    global HOTKEY_TID
    HOTKEY_TID = kernel32.GetCurrentThreadId()

    bindings = [
        (1, CONFIG.get("hotkey_jxl", "F9"), "jxl"),
        (2, CONFIG.get("hotkey_avif", "F10"), "avif"),
    ]
    actions = {}
    for hid, text, fmt in bindings:
        parsed = parse_hotkey(text)
        if parsed is None:
            log("Invalid hotkey config: %s" % text)
            continue
        mods, vk = parsed
        ok = user32.RegisterHotKey(None, hid, mods, vk)
        if ok:
            actions[hid] = fmt
            log("Hotkey registered: %s -> %s" % (text, fmt.upper()))
        else:
            log("Hotkey registration failed (maybe in use): %s" % text)

    msg = wintypes.MSG()
    while True:
        ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
        if ret <= 0:
            break
        if msg.message == WM_HOTKEY:
            fmt = actions.get(msg.wParam)
            if fmt:
                # 单独线程执行截图，避免阻塞消息循环
                threading.Thread(target=do_capture, args=(fmt,), daemon=True).start()
        user32.TranslateMessage(ctypes.byref(msg))
        user32.DispatchMessageW(ctypes.byref(msg))

    for hid in actions:
        user32.UnregisterHotKey(None, hid)
    log("Hotkey thread exited")


def stop_hotkey_thread():
    if HOTKEY_TID:
        user32.PostThreadMessageW(HOTKEY_TID, WM_QUIT, 0, 0)


# =========================================================
# 主程序
# =========================================================

def on_exit(icon, item):
    log("Exit requested")
    stop_hotkey_thread()
    icon.stop()


def open_output(icon, item):
    try:
        os.makedirs(CONFIG["output_dir"], exist_ok=True)
        os.startfile(CONFIG["output_dir"])
    except Exception as exc:
        log("Failed to open output dir: %r" % exc)


def capture_item(fmt):
    def handler(icon, item):
        threading.Thread(target=do_capture, args=(fmt,), daemon=True).start()
    return handler


def build_menu():
    from pystray import MenuItem, Menu
    return Menu(
        MenuItem("Capture JXL (%s)" % CONFIG.get("hotkey_jxl", "F9"), capture_item("jxl")),
        MenuItem("Capture AVIF (%s)" % CONFIG.get("hotkey_avif", "F10"), capture_item("avif")),
        Menu.SEPARATOR,
        MenuItem("Open output folder", open_output),
        MenuItem("Exit", on_exit),
    )


def main():
    load_config()
    log("=" * 48)
    log("Capture tool started (PID %d)" % os.getpid())
    try:
        with open(PID_PATH, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

    global ICON
    import pystray
    ICON = pystray.Icon(
        "ScreenCapture",
        make_icon_image(),
        "Capture Tool (F9=JXL / F10=AVIF)",
        build_menu(),
    )

    global HOTKEY_THREAD
    HOTKEY_THREAD = threading.Thread(target=hotkey_loop, daemon=True)
    HOTKEY_THREAD.start()

    ICON.run()
    log("Capture tool exited")
    try:
        os.remove(PID_PATH)
    except Exception:
        pass


if __name__ == "__main__":
    main()
