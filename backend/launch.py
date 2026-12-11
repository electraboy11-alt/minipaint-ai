"""Starts Hombi Şop (once called Meme Atölyesi) on this computer.

    python launch.py                    server + the page in the default browser (console stays)
    python launch.py --app              server + its own app window; closing the window quits
    python launch.py --install-shortcut put a "Hombi Şop" icon on the desktop

On Windows the app opens in a window of its own, with no browser (pywebview over WebView2,
which Windows 11 has built in; pywebview is installed on first use, BSD-3-Clause). Where that
cannot be had it falls back to a browser. APP_BROWSER in backend/.env picks: window (the
app's own window, the default; "auto" and empty mean the same), edge (an app window via
Chrome/Edge), opera (Opera GX or Opera, in an ordinary window) or default (the system's
default browser). OPERA_PATH can name opera.exe.

The app window is Chrome's, Edge's or Chromium's app mode (no address bar or tabs) with its
own profile in backend/.app-profile, so it runs as a separate app and its process ends when
the window closes. Without such a browser the default browser opens instead, with a small
window to quit the app. If the app already runs, only a window is opened.

The desktop launchers (Meme-Atolyesi-*.bat/.command/.sh) set up .venv and call this.
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser

import logs

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", "8787"))
URL = f"http://localhost:{PORT}/meme.html"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NAME = "Hombi Şop"
# The Windows icon file carries a number: Explorer keeps a picture per file path, so a new
# icon needs a new path for the desktop to show it. Raise it whenever draw_icon changes.
ICON_VERSION = 2
WIN_ICON = f".app-icon-{ICON_VERSION}.ico"
OLD_NAMES = ("Meme Atölyesi",)  # earlier names: their desktop icons are renamed, not doubled
PROFILE = os.path.join(HERE, ".app-profile")
# The app's own window keeps its page storage (choices made in the page) here.
WEBVIEW_DATA = os.path.join(HERE, ".app-webview")
WEBVIEW_PACKAGE = "pywebview>=5.0"
LOG = os.path.join(HERE, "launch.log")
SYSTEM = platform.system()


def port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((HOST, PORT)) == 0


def wait_for_server(seconds: float = 15.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if port_open():
            return True
        time.sleep(0.1)
    return False


def ensure_env() -> None:
    env = os.path.join(HERE, ".env")
    if not os.path.exists(env):
        shutil.copyfile(os.path.join(HERE, ".env.example"), env)
        print(f"\n{env} oluşturuldu. Yapay zekâ için içine OPENAI_API_KEY=... satırını yaz ve uygulamayı yeniden başlat.")
        print("Meme yazısı anahtar olmadan da çalışır.\n")


def app_browser() -> str | None:
    """A Chromium-family browser that can open an app window, or None.

    MEME_APP_BROWSER can name one installed somewhere else.
    """
    candidates: list[str] = [os.environ["MEME_APP_BROWSER"]] if os.environ.get("MEME_APP_BROWSER") else []
    if SYSTEM == "Windows":
        names = [("Microsoft", "Edge", "msedge.exe"), ("Google", "Chrome", "chrome.exe"), ("BraveSoftware", "Brave-Browser", "brave.exe")]
        # The default browser first.
        progid = windows_default_browser().lower()
        names.sort(key=lambda n: 0 if progid.startswith(n[2].split(".")[0][:5]) else 1)
        for vendor, product, exe in names:
            for base in filter(None, [os.environ.get("PROGRAMFILES(X86)"), os.environ.get("PROGRAMFILES"), os.environ.get("LOCALAPPDATA")]):
                candidates.append(os.path.join(base, vendor, product, "Application", exe))
    elif SYSTEM == "Darwin":
        for app in ["Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser"]:
            for base in ["/Applications", os.path.expanduser("~/Applications")]:
                candidates.append(os.path.join(base, f"{app}.app", "Contents", "MacOS", app))
    else:
        for exe in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"]:
            found = shutil.which(exe)
            if found:
                candidates.append(found)
    return next((c for c in candidates if os.path.isfile(c)), None)


def opera_browser() -> str | None:
    """Opera GX (or Opera), if installed. OPERA_PATH in backend/.env can name it."""
    override = os.environ.get("OPERA_PATH", "").strip().strip('"')
    candidates: list[str] = [override] if override else []
    if SYSTEM == "Windows":
        for base in filter(None, [os.environ.get("LOCALAPPDATA"), os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)")]):
            for name in ["Opera GX", "Opera"]:
                candidates += [os.path.join(base, "Programs", name, "opera.exe"), os.path.join(base, name, "opera.exe")]
    elif SYSTEM == "Darwin":
        for app in ["Opera GX", "Opera"]:
            candidates.append(f"/Applications/{app}.app/Contents/MacOS/Opera")
    else:
        candidates += [p for p in (shutil.which("opera"),) if p]
    return next((c for c in candidates if os.path.isfile(c)), None) or registered_opera()


def registered_opera() -> str | None:
    """Opera GX/Opera as Windows lists it among installed browsers, wherever it is installed."""
    if SYSTEM != "Windows":
        return None
    try:
        import winreg
    except ImportError:
        return None
    found: list[str] = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            clients = winreg.OpenKey(hive, r"Software\Clients\StartMenuInternet")
        except OSError:
            continue
        with clients:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(clients, i)
                except OSError:
                    break
                i += 1
                if "opera" not in name.lower():
                    continue
                try:
                    with winreg.OpenKey(clients, name + r"\shell\open\command") as cmd:
                        command = str(winreg.QueryValueEx(cmd, "")[0]).strip()
                except OSError:
                    continue
                exe = command.split('"')[1] if command.startswith('"') else command.split(" ")[0]
                if os.path.isfile(exe):
                    if "gx" in name.lower():
                        found.insert(0, exe)
                    else:
                        found.append(exe)
    return found[0] if found else None


def windows_default_browser() -> str:
    """The ProgId of the default web browser on Windows (e.g. OperaGXStable, MSEdgeHTM), or ''."""
    if SYSTEM != "Windows":
        return ""
    try:
        import winreg
    except ImportError:
        return ""
    # Newer Windows 11 builds keep the choice in UserChoiceLatest, older ones in UserChoice.
    base = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations"
    for scheme in ("https", "http"):
        for leaf in ("UserChoiceLatest", "UserChoice"):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base + "\\" + scheme + "\\" + leaf) as k:
                    progid = str(winreg.QueryValueEx(k, "ProgId")[0])
            except OSError:
                continue
            if progid:
                return progid
    return ""


def browser_choice() -> str:
    """Which window shows the app: "window" (its own, no browser; Windows), "auto" (an app
    window via Chrome or Edge), "opera" or "default" (the system browser).

    APP_BROWSER in backend/.env decides when it is set to auto, opera or default. Otherwise
    Opera GX/Opera opens whenever it is installed, even when it is not the default browser.
    Without Opera the default browser decides: Chrome, Edge or Brave give the app window; any
    other default browser is used as it is, so a browser the user did not choose is never
    brought up.
    """
    setting = os.environ.get("APP_BROWSER", "").strip().lower()
    if setting in ("", "auto", "window") and SYSTEM == "Windows":
        return "window"
    if setting == "edge":
        return "auto"
    if setting in ("auto", "opera", "default"):
        return setting
    progid = windows_default_browser().lower()
    if "opera" in progid or opera_browser():
        return "opera"
    if not progid:
        return "auto"
    if "opera" in progid:
        return "opera"
    if progid.startswith(("msedge", "chrome", "brave")):
        return "auto"
    return "default"


def open_page() -> None:
    """Opens the page in the chosen ordinary browser window."""
    if browser_choice() == "opera":
        exe = opera_browser()
        if exe:
            log(f"open in Opera: {exe}")
            subprocess.Popen([exe, URL], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        log("Opera not found; opening the default browser")
        report_soft(
            "Opera GX bulunamadı, varsayılan tarayıcı açılıyor.\n"
            "Opera GX'in yerini backend/.env içine OPERA_PATH=...\\opera.exe olarak yazabilirsin."
        )
    log("open in the default browser")
    webbrowser.open(URL)


def log(line: str) -> None:
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
    except OSError:
        pass


def report_soft(message: str) -> None:
    """An information box (the app goes on)."""
    print(message)
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo(NAME, message)
        root.destroy()
    except Exception:
        pass


def webview_module():
    """pywebview, installed into .venv the first time (once: a failed install is not tried
    again until requirements change), or None where it cannot be had."""
    try:
        import webview

        return webview
    except ImportError:
        pass
    venv = os.path.join(HERE, ".venv")
    marker = os.path.join(venv, "webview-tried.txt")
    if not os.path.isdir(venv) or os.path.isfile(marker):
        return None
    exe = sys.executable
    console = os.path.join(os.path.dirname(exe), "python.exe")
    if os.path.basename(exe).lower() == "pythonw.exe" and os.path.isfile(console):
        exe = console
    log(f"installing {WEBVIEW_PACKAGE} for the app's own window")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        with open(LOG, "a", encoding="utf-8") as out:
            code = subprocess.call(
                [exe, "-m", "pip", "install", "--disable-pip-version-check", "-q", WEBVIEW_PACKAGE],
                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags, timeout=600,
            )
    except (OSError, subprocess.SubprocessError) as e:
        code = f"{type(e).__name__}: {e}"
    if code != 0:
        log(f"pywebview could not be installed ({code}); the app opens in a browser instead")
        try:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(str(code))
        except OSError:
            pass
        return None
    try:
        import importlib

        importlib.invalidate_caches()
        import webview

        return webview
    except ImportError as e:
        log(f"pywebview installed but not importable: {e}")
        return None


def own_window(holder: dict) -> bool:
    """Shows the app in its own window (pywebview, WebView2 on Windows) until it is closed;
    False when that cannot be done here (then a browser is used)."""
    webview = webview_module()
    if webview is None:
        return False
    try:
        settings = getattr(webview, "settings", None)
        if isinstance(settings, dict):
            settings["ALLOW_DOWNLOADS"] = True  # "Kaydet" saves the meme (to Downloads)
        window = webview.create_window(NAME, URL, width=1280, height=860, min_size=(420, 600))
        holder["webview"] = window
        if SYSTEM == "Windows":
            try:
                window.events.shown += lambda: set_window_icon(window)
            except AttributeError:  # an older pywebview without window events
                pass
        log("open in the app's own window (pywebview)")
        webview.start(private_mode=False, storage_path=WEBVIEW_DATA)
        return True
    except Exception as e:  # no WebView2 runtime, a broken install
        log(f"the app's own window failed, opening a browser instead: {type(e).__name__}: {e}")
        holder.pop("webview", None)
        return False


def windows_icon() -> str:
    """The app icon as a Windows .ico file, drawn when it is not there yet."""
    path = os.path.join(HERE, WIN_ICON)
    if not os.path.isfile(path):
        draw_icon(256).save(path, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    return path


def set_window_icon(window) -> None:
    """Gives the own window (and its taskbar button) the app icon instead of Python's.
    pywebview's Windows form is a .NET Form; its icon is set on the form's own thread."""
    try:
        from System import Action  # type: ignore[import-not-found]  # pythonnet, loaded by pywebview
        from System.Drawing import Icon  # type: ignore[import-not-found]

        form = window.native
        icon = Icon(windows_icon())
        form.Invoke(Action(lambda: setattr(form, "Icon", icon)))
    except Exception as e:  # an older pywebview, another backend: the window works without it
        log(f"window icon not set: {type(e).__name__}: {e}")


def open_app_window() -> subprocess.Popen | None:
    """Opens the app window; returns its process, or None without an app-mode browser or when
    APP_BROWSER asks for an ordinary browser window."""
    if browser_choice() not in ("auto", "window"):
        return None
    exe = app_browser()
    if exe is None:
        return None
    args = [
        exe,
        f"--app={URL}",
        f"--user-data-dir={PROFILE}",
        "--no-first-run",
        "--no-default-browser-check",
        "--window-size=560,900",
    ]
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def quit_window(on_quit) -> bool:
    """A small window with a Quit button, for when the page is in the ordinary browser."""
    try:
        import tkinter as tk
    except ImportError:
        return False
    from tkinter import messagebox

    root = tk.Tk()
    root.title(NAME)
    root.resizable(False, False)
    tk.Label(
        root,
        text=f"{NAME} çalışıyor.\nTarayıcıda açıldı: {URL}\n\nBu pencere açık kaldıkça uygulama çalışır.\nKapatma; istersen simge durumuna küçült.",
        padx=24, pady=16, justify="center",
    ).pack()
    tk.Button(root, text="Tarayıcıda yeniden aç", command=open_page).pack(pady=(0, 6))
    tk.Button(root, text="Uygulamayı kapat", command=root.destroy).pack(pady=(0, 16))

    def ask_before_closing() -> None:
        # The window's X is easy to press by mistake, and closing it ends the app.
        if messagebox.askyesno(NAME, "Uygulama kapansın mı?\n\nKapanırsa sayfadaki yapay zekâ ve meme oluşturma çalışmaz.", parent=root):
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", ask_before_closing)
    root.mainloop()
    on_quit()
    return True


def start_server():
    import uvicorn

    sys.path.insert(0, HERE)
    server = uvicorn.Server(uvicorn.Config("app:app", host=HOST, port=PORT, log_level="warning"))

    def serve() -> None:
        try:
            server.run()
        except BaseException:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "server failed\n" + traceback.format_exc() + "\n")
            raise

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return server, thread


def update_packages() -> None:
    """Installs what requirements.txt gained since the last install. The desktop icon starts
    the app without the .bat that does this, so an update would otherwise miss new packages."""
    venv = os.path.join(HERE, ".venv")
    wanted = os.path.join(HERE, "requirements.txt")
    marker = os.path.join(venv, "installed.txt")
    if not os.path.isdir(venv) or not os.path.isfile(wanted):
        return
    try:
        with open(wanted, "rb") as f:
            want = f.read()
        with open(marker, "rb") as f:
            if f.read() == want:
                return
    except OSError:
        pass  # no marker yet: install
    exe = sys.executable
    console = os.path.join(os.path.dirname(exe), "python.exe")
    if os.path.basename(exe).lower() == "pythonw.exe" and os.path.isfile(console):
        exe = console
    log("installing packages from requirements.txt")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        with open(LOG, "a", encoding="utf-8") as out:
            code = subprocess.call(
                [exe, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", wanted],
                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags, timeout=900,
            )
    except (OSError, subprocess.SubprocessError) as e:
        log(f"package install failed: {e}")
        return
    if code != 0:
        log(f"package install failed, exit code {code}")
        return
    try:
        with open(marker, "wb") as f:
            f.write(want)
    except OSError:
        pass
    log("packages installed")


def load_settings() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(os.path.join(HERE, ".env"))


def wait_for_port_free(seconds: float = 30.0) -> None:
    """After an update the old app is still closing: wait until its port is free."""
    end = time.time() + seconds
    while port_open() and time.time() < end:
        time.sleep(0.5)


def restarter(app_mode: bool, server, holder: dict):
    """What the app calls after an update: start a new copy of this program (which waits for
    the port, installs new packages and opens a window), then end this one."""
    def restart() -> None:
        log("restarting after an update")
        args = [sys.executable, os.path.abspath(__file__), *(["--app"] if app_mode else []), "--after-update"]
        if os.name == "nt":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            subprocess.Popen(args, cwd=HERE, creationflags=flags, close_fds=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(args, cwd=HERE, start_new_session=True, close_fds=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        server.should_exit = True
        window = holder.get("window")
        if window is not None and window.poll() is None:
            window.terminate()
        own = holder.get("webview")
        if own is not None:
            try:
                own.destroy()
            except Exception:
                pass
        # Whatever the main thread is waiting on (a window, a console), this copy ends now.
        threading.Timer(3.0, lambda: os._exit(0)).start()

    return restart


def run(app_mode: bool, after_update: bool = False) -> None:
    os.chdir(HERE)
    if after_update:
        wait_for_port_free()
    ensure_env()
    load_settings()
    log(
        f"start ({'app' if app_mode else 'console'}): folder={ROOT} "
        f"APP_BROWSER={os.environ.get('APP_BROWSER', '')!r} default={windows_default_browser()!r} "
        f"choice={browser_choice()} opera={opera_browser()!r}"
    )
    if port_open():
        # Already running: just bring up a window.
        if app_mode and browser_choice() == "window" and own_window({}):
            return
        if not (app_mode and open_app_window()):
            open_page()
        return
    update_packages()
    server, thread = start_server()
    if not wait_for_server():
        raise RuntimeError(f"Sunucu {PORT} portunda açılamadı. Başka bir program bu portu kullanıyor olabilir.")
    holder: dict = {}
    backend = sys.modules.get("app")
    if backend is not None and hasattr(backend, "app"):
        backend.app.state.restart = restarter(app_mode, server, holder)

    def stop() -> None:
        server.should_exit = True
        thread.join(timeout=5)

    if app_mode and browser_choice() == "window" and own_window(holder):
        stop()  # the window was closed: the app ends with it
        return
    if app_mode:
        window = open_app_window()
        holder["window"] = window
        if window is not None:
            window.wait()
            # The browser may hand the window to a process already using our profile and exit at
            # once; then keep serving while that window is open.
            while window.returncode == 0 and profile_in_use():
                time.sleep(1)
            stop()
            return
    open_page()
    if app_mode and quit_window(stop):
        return
    print(f"{NAME} çalışıyor: {URL}")
    print("Kapatmak için bu pencereyi kapat (ya da Ctrl+C).")
    try:
        thread.join()
    except KeyboardInterrupt:
        stop()


def profile_in_use() -> bool:
    """Whether a browser still holds the app profile.

    macOS/Linux: the SingletonLock link exists only while the browser runs. Windows: the
    lockfile can stay after the browser quits, but it cannot be deleted while it is open.
    """
    if SYSTEM == "Windows":
        lock = os.path.join(PROFILE, "lockfile")
        if not os.path.exists(lock):
            return False
        try:
            os.remove(lock)
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    # The link points at "<host>-<pid>"; a browser that crashed or was killed leaves it behind.
    try:
        target = os.readlink(os.path.join(PROFILE, "SingletonLock"))
    except OSError:
        return False
    pid = target.rsplit("-", 1)[-1]
    if not pid.isdigit():
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# --- Desktop shortcut ---------------------------------------------------------------------------


def draw_icon(size: int):
    """The app icon (same shapes as src/meme-app/icon.svg), as a Pillow image: a goofy face
    with crossed eyes and its tongue out, on the page's yellow."""
    from PIL import Image, ImageDraw

    k = 4  # draw large, then scale down for smooth edges
    s = size * k
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = s / 256
    ink, white, yellow, pink = (0x1C, 0x1C, 0x1E), "white", (0xF5, 0xB8, 0x33), (0xFF, 0x6B, 0x8B)

    def box(cx, cy, rx, ry=None):
        ry = rx if ry is None else ry
        return [(cx - rx) * u, (cy - ry) * u, (cx + rx) * u, (cy + ry) * u]

    def line(x1, y1, x2, y2, w):
        d.line([x1 * u, y1 * u, x2 * u, y2 * u], fill=ink, width=int(w * u))
        for x, y in ((x1, y1), (x2, y2)):  # round caps
            d.ellipse(box(x, y, w / 2), fill=ink)

    # The tile, its outline straddling the edge as an SVG stroke does.
    d.rounded_rectangle([7 * u, 7 * u, 249 * u, 249 * u], radius=61 * u, fill=ink)
    d.rounded_rectangle([17 * u, 17 * u, 239 * u, 239 * u], radius=51 * u, fill=yellow)
    for cx, cy, r, px, py, pr in ((90, 104, 34, 104, 114, 13), (168, 98, 24, 158, 106, 9)):
        d.ellipse(box(cx, cy, r + 4), fill=ink)
        d.ellipse(box(cx, cy, r - 4), fill=white)
        d.ellipse(box(px, py, pr), fill=ink)
    line(146, 62, 194, 50, 10)
    d.chord(box(130, 152, 66, 48), start=0, end=180, fill=ink)
    for x in (96, 118):  # two buck teeth
        d.rounded_rectangle([x * u, 150 * u, (x + 18) * u, 170 * u], radius=3 * u, fill=white)
    d.ellipse(box(152, 196, 27, 25), fill=ink)
    d.ellipse(box(152, 196, 21, 19), fill=pink)
    line(152, 184, 152, 204, 5)
    return img.resize((size, size), Image.LANCZOS)


def desktop_dir() -> str:
    if SYSTEM == "Windows":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    elif SYSTEM == "Linux":
        try:
            out = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return os.path.join(os.path.expanduser("~"), "Desktop")


def ps_quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def rename_old_shortcuts(desktop: str = "") -> None:
    """After a rename, the desktop icon under an earlier name takes the new one (it still
    points at the same launcher), so the desktop does not end up with two icons."""
    if SYSTEM not in ("Windows", "Darwin"):
        return
    ext = ".lnk" if SYSTEM == "Windows" else ".app"
    desktop = desktop or desktop_dir()
    new = os.path.join(desktop, NAME + ext)
    for old_name in OLD_NAMES:
        old = os.path.join(desktop, old_name + ext)
        try:
            if os.path.exists(old):
                if os.path.exists(new):
                    if os.path.isdir(old):
                        shutil.rmtree(old)
                    else:
                        os.remove(old)
                else:
                    os.replace(old, new)
        except OSError:
            pass


def refresh_icon() -> None:
    """Brings a new icon from an update to the desktop. On Windows the icon is drawn under a
    new file name and the shortcut is made again to point at it (Explorer would keep showing
    the old picture for the old path); elsewhere the picture is redrawn in place."""
    try:
        if SYSTEM == "Windows":
            if os.path.isfile(os.path.join(HERE, WIN_ICON)):
                return
            if os.path.isfile(os.path.join(desktop_dir(), f"{NAME}.lnk")):
                install_shortcut()
            for name in os.listdir(HERE):
                if name.startswith(".app-icon") and name.endswith(".ico") and name != WIN_ICON:
                    os.remove(os.path.join(HERE, name))
            windows_icon()  # also with no shortcut, so this is checked once
            return
        path = os.path.join(HERE, ".app-icon.png")
        if os.path.isfile(path):
            draw_icon(256).save(path)
    except (OSError, ImportError, ValueError, subprocess.SubprocessError):
        pass


def install_shortcut() -> str:
    """Puts the app on the desktop; returns where."""
    desktop = desktop_dir()
    os.makedirs(desktop, exist_ok=True)
    rename_old_shortcuts(desktop)
    python = sys.executable
    if SYSTEM == "Windows":
        icon = os.path.join(HERE, WIN_ICON)
        draw_icon(256).save(icon, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        pythonw = os.path.join(os.path.dirname(python), "pythonw.exe")
        target = pythonw if os.path.isfile(pythonw) else python
        link = os.path.join(desktop, f"{NAME}.lnk")
        script = (
            "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + ps_quote(link) + ");"
            "$s.TargetPath = " + ps_quote(target) + ";"
            "$s.Arguments = " + ps_quote('"' + os.path.join(HERE, "launch.py") + '" --app') + ";"
            "$s.WorkingDirectory = " + ps_quote(HERE) + ";"
            "$s.IconLocation = " + ps_quote(icon) + ";"
            "$s.Description = " + ps_quote(NAME) + ";"
            "$s.Save()"
        )
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], check=True, timeout=60)
        return link
    if SYSTEM == "Darwin":
        app = os.path.join(desktop, f"{NAME}.app")
        macos = os.path.join(app, "Contents", "MacOS")
        res = os.path.join(app, "Contents", "Resources")
        os.makedirs(macos, exist_ok=True)
        os.makedirs(res, exist_ok=True)
        draw_icon(1024).save(os.path.join(res, "icon.icns"))
        run_sh = os.path.join(macos, "run")
        with open(run_sh, "w", encoding="utf-8") as f:
            f.write(f'#!/bin/bash\ncd "{HERE}" || exit 1\nexec "{python}" launch.py --app >> "{LOG}" 2>&1\n')
        os.chmod(run_sh, 0o755)
        with open(os.path.join(app, "Contents", "Info.plist"), "w", encoding="utf-8") as f:
            f.write(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
                '<plist version="1.0"><dict>\n'
                f"<key>CFBundleName</key><string>{NAME}</string>\n"
                f"<key>CFBundleDisplayName</key><string>{NAME}</string>\n"
                "<key>CFBundleIdentifier</key><string>local.meme-atolyesi</string>\n"
                "<key>CFBundleExecutable</key><string>run</string>\n"
                "<key>CFBundleIconFile</key><string>icon</string>\n"
                "<key>CFBundlePackageType</key><string>APPL</string>\n"
                "<key>CFBundleVersion</key><string>1</string>\n"
                "</dict></plist>\n"
            )
        return app
    icon = os.path.join(HERE, ".app-icon.png")
    draw_icon(256).save(icon)
    entry = (
        "[Desktop Entry]\nType=Application\n"
        f"Name={NAME}\nIcon={icon}\n"
        f'Exec="{python}" "{os.path.join(HERE, "launch.py")}" --app\n'
        f"Path={HERE}\nTerminal=false\nCategories=Graphics;\n"
    )
    paths = [os.path.join(desktop, "meme-atolyesi.desktop")]
    apps = os.path.join(os.path.expanduser("~"), ".local", "share", "applications")
    if os.path.isdir(os.path.dirname(apps)):
        os.makedirs(apps, exist_ok=True)
        paths.append(os.path.join(apps, "meme-atolyesi.desktop"))
    for p in paths:
        with open(p, "w", encoding="utf-8") as f:
            f.write(entry)
        os.chmod(p, 0o755)
    return paths[0]


def report(message: str) -> None:
    """Shows an error to someone who started the app without a console, and logs it."""
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + message + "\n")
    except OSError:
        pass
    print(message, file=sys.stderr)
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(NAME, message)
        root.destroy()
    except Exception:
        pass


def give_streams() -> None:
    """Without a console (pythonw on Windows, the macOS .app) sys.stdout/stderr are None, and
    libraries that write to them or ask isatty() fail; send them to the log file instead."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log = open(LOG, "a", encoding="utf-8", buffering=1)
    except OSError:
        log = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log


def watch_crashes() -> None:
    """A crash inside native code (the graphics driver, running out of memory) leaves no
    Python error; faulthandler still writes where it happened into the log."""
    import faulthandler

    try:
        global _crash_log
        _crash_log = open(LOG, "a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=_crash_log, all_threads=True)
    except OSError:
        pass


_crash_log = None


def main() -> None:
    for name in ("launch.log", "local-ai-worker.log", "setup-local.log"):
        logs.rotate(os.path.join(HERE, name))
    give_streams()
    watch_crashes()
    args = sys.argv[1:]
    try:
        if "--install-shortcut" in args:
            where = install_shortcut()
            print(f"Masaüstüne eklendi: {where}")
            return
        if "--app" in args:
            rename_old_shortcuts()
            refresh_icon()
        run(app_mode="--app" in args, after_update="--after-update" in args)
    except Exception as e:
        report(f"{NAME} açılamadı: {e}\n\nAyrıntı: {LOG}")
        try:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(traceback.format_exc() + "\n")
        except OSError:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
