"""Punto de entrada de RinneVerse: launch.py --share

En Google Colab (o usando --start-comfy), clona automáticamente ComfyUI,
instala dependencias, lo arranca en segundo plano (sin ngrok) y lanza Gradio.
"""

from __future__ import annotations

import argparse
import atexit
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_COMFY_REPO = "https://github.com/elmerotrikitrakatelas-bit/ComfyUI.git"


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ or Path("/content").exists()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"▶ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_rinneverse_deps() -> None:
    req = ROOT_DIR / "requirements.txt"
    if req.exists():
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])


def setup_and_start_comfyui(
    comfy_dir: Path,
    comfy_repo: str,
    comfy_port: int,
    install_deps: bool = True,
) -> subprocess.Popen | None:
    import requests

    comfy_url = f"http://127.0.0.1:{comfy_port}"
    try:
        if requests.get(f"{comfy_url}/system_stats", timeout=1.5).status_code == 200:
            print(f"✅ ComfyUI ya está corriendo en {comfy_url}", flush=True)
            return None
    except Exception:
        pass

    if not (comfy_dir / "main.py").exists():
        print(f"📥 Clonando ComfyUI desde {comfy_repo}...", flush=True)
        run_cmd(["git", "clone", "--depth", "1", comfy_repo, str(comfy_dir)])

    if install_deps:
        comfy_req = comfy_dir / "requirements.txt"
        if comfy_req.exists():
            print("📦 Instalando dependencias de ComfyUI...", flush=True)
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(comfy_req)])

    log_path = ROOT_DIR / "comfyui.log"
    print(f"🚀 Arrancando ComfyUI en segundo plano (log: {log_path})...", flush=True)
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            str(comfy_port),
            "--lowvram",
            "--preview-method",
            "auto",
        ],
        cwd=str(comfy_dir),
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    def _cleanup() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        try:
            log_file.close()
        except Exception:
            pass

    atexit.register(_cleanup)

    print("⏳ Esperando a que ComfyUI responda...", flush=True)
    for _ in range(90):
        if proc.poll() is not None:
            print(f"❌ ComfyUI se cerró antes de tiempo. Revisa {log_path}", flush=True)
            return proc
        try:
            if requests.get(f"{comfy_url}/system_stats", timeout=2).status_code == 200:
                print(f"✅ ComfyUI listo en {comfy_url}", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(2)

    print(f"⚠️ ComfyUI tardó más de lo esperado; revisa {log_path}", flush=True)
    return proc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lanza la interfaz Gradio de RinneVerse.")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Crea un enlace público gradio.live (ideal para Google Colab).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Puerto local para Gradio (default: 7860).",
    )
    parser.add_argument(
        "--comfy-url",
        type=str,
        default="http://127.0.0.1:8188",
        help="URL del backend ComfyUI (default: http://127.0.0.1:8188).",
    )
    parser.add_argument(
        "--comfy-port",
        type=int,
        default=8188,
        help="Puerto local donde arranca ComfyUI (default: 8188).",
    )
    parser.add_argument(
        "--comfy-dir",
        type=str,
        default=str(ROOT_DIR / "ComfyUI"),
        help="Ruta local de la carpeta ComfyUI (para guardar descargas de CivitAI).",
    )
    parser.add_argument(
        "--comfy-repo",
        type=str,
        default=DEFAULT_COMFY_REPO,
        help="Repositorio Git de ComfyUI a clonar si no existe.",
    )
    parser.add_argument(
        "--start-comfy",
        action="store_true",
        help="Fuerza clonar/instalar/arrancar ComfyUI en segundo plano incluso fuera de Colab.",
    )
    parser.add_argument(
        "--skip-deps",
        action="store_true",
        help="No ejecuta pip install automáticamente.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="No abre el navegador automáticamente al arrancar en local.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    auto_comfy = args.start_comfy or is_colab()

    if auto_comfy and not args.skip_deps:
        ensure_rinneverse_deps()

    if auto_comfy:
        setup_and_start_comfyui(
            comfy_dir=Path(args.comfy_dir),
            comfy_repo=args.comfy_repo,
            comfy_port=args.comfy_port,
            install_deps=not args.skip_deps,
        )

    from app import build_ui

    demo = build_ui(comfy_url=args.comfy_url, comfy_dir=args.comfy_dir)
    demo.queue().launch(
        server_name="0.0.0.0" if args.share else "127.0.0.1",
        server_port=args.port,
        share=args.share,
        inbrowser=not args.share and not args.no_browser,
    )


if __name__ == "__main__":
    main()
