"""Sets up the AI to run on this computer instead of OpenAI (AI_PROVIDER=local).

    python setup_local_ai.py            install packages, download the models, switch to local
    python setup_local_ai.py --off      switch back to OpenAI (packages and models are kept)
    python setup_local_ai.py --pause    wait for Enter at the end (when the app opens a window)

It installs PyTorch (the build for an NVIDIA graphics card when there is one), diffusers and
the other packages in requirements-local.txt into this Python, downloads the models once
(about 13-15 GB with the inpainting model, the line-keeping ControlNet, the face-identity adapter and the Turkish-to-English translator, into the Hugging Face cache in
the home folder) and writes AI_PROVIDER=local
into backend/.env. Run it with the app's Python: the Yerel-Yapay-Zeka-Kur launchers do.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.join(HERE, ".env")
SYSTEM = platform.system()
# Newest first; PyTorch publishes its NVIDIA builds per CUDA version.
CUDA_INDEXES = ["cu130", "cu129", "cu128", "cu126"]


def say(text: str) -> None:
    print(text, flush=True)


def pip(*args: str) -> bool:
    return subprocess.call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args]) == 0


def has_nvidia() -> bool:
    exe = shutil.which("nvidia-smi")
    if exe is None and SYSTEM == "Windows":
        candidate = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        exe = candidate if os.path.isfile(candidate) else None
    if exe is None:
        return False
    try:
        out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def torch_state() -> str:
    """'cuda', 'cpu' or 'missing' for the torch installed in this Python (checked in a child,
    so a reinstall is seen)."""
    code = "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return "missing"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() in ("cuda", "cpu") else "missing"


def install_torch(nvidia: bool) -> str:
    state = torch_state()
    if state == "cuda" or (state == "cpu" and not nvidia):
        return state
    if nvidia and SYSTEM == "Windows":
        # On Windows the default package is processor-only; the graphics-card builds come
        # from PyTorch's own index.
        for tag in CUDA_INDEXES:
            say(f"\nPyTorch (NVIDIA, {tag}) kuruluyor; birkaç GB, sürebilir...")
            if state != "missing":
                subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torch"])
            if pip("torch", "--index-url", f"https://download.pytorch.org/whl/{tag}"):
                state = torch_state()
                if state == "cuda":
                    return state
        say("\nEkran kartı sürümü kurulamadı; işlemci sürümü kuruluyor (yavaş çalışır).")
    else:
        say("\nPyTorch kuruluyor...")
    if state == "missing" or state == "cpu" and nvidia:
        pip("--upgrade", "torch")
    return torch_state()


def set_env(name: str, value: str) -> None:
    lines = []
    if os.path.isfile(ENV):
        with open(ENV, encoding="utf-8") as f:
            lines = f.read().splitlines()
    else:
        example = os.path.join(HERE, ".env.example")
        if os.path.isfile(example):
            with open(example, encoding="utf-8") as f:
                lines = f.read().splitlines()
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == name:
            lines[i] = f"{name}={value}"
            break
    else:
        lines += ["", "# openai (default) or local (on this computer; set up by setup_local_ai.py).", f"{name}={value}"]
    with open(ENV, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    if "--off" in sys.argv:
        set_env("AI_PROVIDER", "openai")
        say("Yapay zekâ yeniden OpenAI'ye bağlandı. Uygulamayı yeniden başlat.")
        return 0

    free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1024**3
    say("Yapay zekâ bu bilgisayarda çalışacak şekilde kuruluyor.")
    say(f"Yaklaşık 15-20 GB indirilecek ve diske yazılacak (boş yer: {free_gb:.0f} GB). İnternet gerekir; sonra gerekmez.")
    if free_gb < 20:
        say("UYARI: diskte 20 GB'tan az boş yer var; kurulum yarıda kalabilir.")

    sys.path.insert(0, HERE)
    try:
        from local_ai import page_file_gb, total_ram_gb

        ram, page = total_ram_gb(), page_file_gb()
    except Exception:
        ram, page = 0.0, None
    if ram:
        say(f"Bellek (RAM): {ram:.0f} GB.")
        if ram < 12:
            say("UYARI: 12 GB'tan az bellek var. Kurulum sırasında diğer programları (oyun, Chrome/Opera sekmeleri) kapat.")

    if page is not None and ram and ram < 16 and page < 16:
        say(f"\nUYARI: Windows sanal belleği (disk üzerindeki ek bellek) {page:.0f} GB. Bellek 8-16 GB olan bilgisayarlarda")
        say("model yüklenirken uygulama çökebilir ya da bilgisayar donabilir. 16-24 GB'a çıkarman önerilir:")
        say("  1. Başlat'a 'Gelişmiş sistem ayarlarını görüntüle' yaz ve aç.")
        say("  2. Performans bölümünde Ayarlar > Gelişmiş sekmesi > Sanal bellek: Değiştir.")
        say("  3. 'Tüm sürücüler için disk belleği dosyası boyutunu otomatik yönet' işaretini kaldır.")
        say("  4. C: sürücüsünü seç, Özel boyut: Başlangıç boyutu 16384, En büyük boyut 24576 (MB) yaz, Ayarla, Tamam.")
        say("  5. Bilgisayarı yeniden başlat. (Kurulum yine de devam ediyor.)")
    nvidia = has_nvidia() if SYSTEM != "Darwin" else False
    say("NVIDIA ekran kartı bulundu." if nvidia else "NVIDIA ekran kartı bulunamadı.")
    state = install_torch(nvidia)
    if state == "missing":
        say("\nPyTorch kurulamadı. Yukarıdaki hatayı bana gönder.")
        return 1

    say("\nDiğer paketler kuruluyor...")
    if not pip("-r", os.path.join(HERE, "requirements-local.txt")):
        say("\nPaketler kurulamadı. Yukarıdaki hatayı bana gönder.")
        return 1
    # For translating Turkish prompts; optional, so a failure does not stop the setup.
    if not pip("sentencepiece"):
        say("\nÇeviri paketi kurulamadı; Türkçe istekler çevrilmeden gider (İngilizce yazabilirsin).")

    say("\nModeller indiriliyor ve deneniyor (ilk seferde uzun sürer)...")
    sys.path.insert(0, HERE)
    try:
        import local_ai

        where = {"cuda": "ekran kartında", "mps": "Apple çipinde", "cpu": "işlemcide (yavaş)"}[local_ai.device()]
        names = local_ai.warm_up()
    except Exception as e:
        say(f"\nModeller indirilemedi: {type(e).__name__}: {e}")
        say("İnternet bağlantısını ve boş disk yerini kontrol edip yeniden dene; olmazsa bu hatayı bana gönder.")
        return 1

    if not any("inpainting" in n for n in names):
        say("\nNot: boyanan yeri doldurma modeli indirilemedi; boyalı düzenlemeler daha kaba olur. Sonra yeniden çalıştırabilirsin.")
    set_env("AI_PROVIDER", "local")
    say(f"\nHazır. Yapay zekâ bu bilgisayarda, {where} çalışacak ({', '.join(names)}).")
    say("Uygulama sayfası kendiliğinden yerel yapay zekâya geçer. OpenAI anahtarı gerekmez.")
    if state != "cuda" and SYSTEM != "Darwin":
        say("Not: ekran kartı kullanılamıyor; her görsel birkaç dakika sürebilir.")
    return 0


if __name__ == "__main__":
    code = main()
    if "--pause" in sys.argv:
        # Started from the app in its own window: leave the result readable.
        try:
            input("\nPencereyi kapatmak için Enter'a bas.")
        except EOFError:
            pass
    sys.exit(code)
