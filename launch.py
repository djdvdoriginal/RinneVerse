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
DEFAULT_COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
DEFAULT_CUSTOM_NODES = [
    "https://github.com/cubiq/ComfyUI_InstantID.git",
    "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git",
    "https://github.com/city96/ComfyUI-GGUF.git",
    "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
]


def is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ or Path("/content").exists()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"▶ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_rinneverse_deps() -> None:
    req = ROOT_DIR / "requirements.txt"
    if req.exists():
        run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req)])


def ensure_custom_nodes(comfy_dir: Path, install_deps: bool = True) -> None:
    nodes_dir = comfy_dir / "custom_nodes"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    for repo_url in DEFAULT_CUSTOM_NODES:
        name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
        dest = nodes_dir / name
        if not dest.exists():
            print(f"🔌 Clonando nodo {name}...", flush=True)
            run_cmd(["git", "clone", "--depth", "1", repo_url, str(dest)])
        if install_deps:
            req = dest / "requirements.txt"
            if req.exists():
                print(f"📦 Instalando dependencias de {name}...", flush=True)
                run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req)])
    if install_deps:
        # Evita VersionError de sentencepiece/protobuf al cargar UMT5 GGUF en ComfyUI-GGUF.
        run_cmd([sys.executable, "-m", "pip", "install", "--upgrade", "protobuf"])


def setup_and_start_comfyui(
    comfy_dir: Path,
    comfy_repo: str,
    comfy_port: int,
    install_deps: bool = True,
    vram_mode: str = "auto",
    cache_none: bool = False,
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
            run_cmd([sys.executable, "-m", "pip", "install", "-r", str(comfy_req)])

    ensure_custom_nodes(comfy_dir, install_deps=install_deps)

    # Corrige la carpeta anidada antelopev2/antelopev2 que crea insightface al descomprimir.
    ant_dir = comfy_dir / "models" / "insightface" / "models" / "antelopev2"
    ant_nested = ant_dir / "antelopev2"
    if ant_nested.is_dir():
        for item in ant_nested.iterdir():
            dest = ant_dir / item.name
            if not dest.exists():
                item.rename(dest)
        try:
            ant_nested.rmdir()
        except Exception:
            pass

    comfy_cmd = [
        sys.executable,
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(comfy_port),
        "--preview-method",
        "auto",
        "--disable-pinned-memory",
    ]
    if vram_mode != "auto":
        comfy_cmd.append(f"--{vram_mode}")
    if cache_none:
        comfy_cmd.append("--cache-none")

    print(f"🚀 Arrancando ComfyUI en segundo plano (vram: {vram_mode}, output en vivo)...", flush=True)
    proc = subprocess.Popen(
        comfy_cmd,
        cwd=str(comfy_dir),
        stdout=sys.stdout,
        stderr=sys.stderr,
    )

    def _cleanup() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    atexit.register(_cleanup)

    print("⏳ Esperando a que ComfyUI responda...", flush=True)
    for _ in range(90):
        if proc.poll() is not None:
            print("❌ ComfyUI se cerró antes de tiempo (revisa el output de arriba).", flush=True)
            return proc
        try:
            if requests.get(f"{comfy_url}/system_stats", timeout=2).status_code == 200:
                print(f"✅ ComfyUI listo en {comfy_url}", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(2)

    print("⚠️ ComfyUI tardó más de lo esperado; revisa el output de arriba.", flush=True)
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
        "--vram-mode",
        type=str,
        default="auto",
        choices=["auto", "highvram", "normalvram", "lowvram"],
        help="Modo de VRAM para ComfyUI (default: auto).",
    )
    parser.add_argument(
        "--cache-none",
        action="store_true",
        help="Desactiva la caché de RAM de ComfyUI (útil en Colab T4 para Wan 2.2).",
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

    comfy_proc: subprocess.Popen | None = None
    if auto_comfy:
        comfy_proc = setup_and_start_comfyui(
            comfy_dir=Path(args.comfy_dir),
            comfy_repo=args.comfy_repo,
            comfy_port=args.comfy_port,
            install_deps=not args.skip_deps,
            vram_mode=args.vram_mode,
            cache_none=args.cache_none,
        )

    import inspect
    from app import CUSTOM_CSS, CUSTOM_JS, build_ui

    demo = build_ui(
        comfy_url=args.comfy_url,
        comfy_dir=args.comfy_dir,
        comfy_port=args.comfy_port,
        vram_mode=args.vram_mode,
        initial_cache_none=args.cache_none,
        comfy_proc=comfy_proc,
    )
    launch_kwargs = {
        "server_name": "0.0.0.0" if args.share else "127.0.0.1",
        "server_port": args.port,
        "share": args.share,
        "inbrowser": not args.share and not args.no_browser,
    }
    launch_params = inspect.signature(demo.launch).parameters
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    if "js" in launch_params:
        launch_kwargs["js"] = CUSTOM_JS
    demo.queue().launch(**launch_kwargs)


if __name__ == "__main__":
    main()
