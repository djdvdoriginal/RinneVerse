"""Punto de entrada de RinneVerse: launch.py --share"""

from __future__ import annotations

import argparse
from pathlib import Path

from app import build_ui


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
        "--comfy-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "ComfyUI"),
        help="Ruta local de la carpeta ComfyUI (para guardar descargas de CivitAI).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="No abre el navegador automáticamente al arrancar en local.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = build_ui(comfy_url=args.comfy_url, comfy_dir=args.comfy_dir)
    demo.queue().launch(
        server_name="0.0.0.0" if args.share else "127.0.0.1",
        server_port=args.port,
        share=args.share,
        inbrowser=not args.share and not args.no_browser,
    )


if __name__ == "__main__":
    main()
