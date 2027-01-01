"""Descargador en streaming para CivitAI (compatible con local y Google Colab)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import requests


def resolve_civitai_token(manual_token: str | None = None) -> str | None:
    """Obtiene el token desde el campo manual, entorno o secretos de Colab."""
    if manual_token and manual_token.strip():
        return manual_token.strip()

    env_token = os.environ.get("CIVITAI_TOKEN", "").strip()
    if env_token:
        return env_token

    try:
        from google.colab import userdata  # type: ignore

        colab_token = userdata.get("CIVITAI_TOKEN")
        if colab_token:
            return colab_token.strip()
    except Exception:
        pass

    return None


def get_models_folder(comfy_dir: str | Path, model_type: str) -> Path:
    """Devuelve la carpeta destino dentro de ComfyUI/models."""
    subfolder = "checkpoints" if model_type.lower() == "checkpoint" else "loras"
    folder = Path(comfy_dir) / "models" / subfolder
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _extract_filename(content_disposition: str | None, model_id: str) -> str:
    if not content_disposition:
        return f"modelo_{model_id}.safetensors"
    if "filename=" in content_disposition:
        return content_disposition.split("filename=")[-1].strip(' "\';')
    return f"modelo_{model_id}.safetensors"


def download_direct_url(
    url: str,
    dest_path: str | Path,
    *,
    token: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[bool, str, Path | None]:
    """Descarga un archivo directo (Hugging Face o CivitAI) reportando progreso en vivo."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_url = url
    if token and ("civitai.com" in url or "civitai.red" in url) and "token=" not in url:
        sep = "&" if "?" in url else "?"
        final_url = f"{url}{sep}token={token}"

    try:
        with requests.get(final_url, stream=True, allow_redirects=True, timeout=60) as resp:
            resp.raise_for_status()
            server_host = urlparse(resp.url).netloc or urlparse(final_url).netloc
            total_bytes = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            start_time = time.monotonic()

            if progress_cb:
                progress_cb(0.0, f"Descargando {dest.name} desde {server_host}...")

            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    elapsed = max(time.monotonic() - start_time, 0.001)
                    mb_done = downloaded / (1024 * 1024)
                    speed_mbs = mb_done / elapsed
                    if total_bytes > 0:
                        ratio = min(downloaded / total_bytes, 1.0)
                        mb_total = total_bytes / (1024 * 1024)
                        if progress_cb:
                            progress_cb(
                                ratio,
                                f"{dest.name} | {mb_done:.1f} / {mb_total:.1f} MB | {speed_mbs:.1f} MB/s | {server_host}",
                            )
                    elif progress_cb:
                        progress_cb(
                            0.5,
                            f"{dest.name} | {mb_done:.1f} MB | {speed_mbs:.1f} MB/s | {server_host}",
                        )

        if dest.exists() and dest.stat().st_size > 1_000_000:
            mb_final = dest.stat().st_size / (1024 * 1024)
            return True, f"✅ Listo: {dest.name} ({mb_final:.1f} MB)", dest
        return False, f"❌ El archivo descargado parece incompleto: {dest}", None
    except Exception as exc:
        return False, f"❌ Error descargando {dest.name}: {exc}", None


def download_from_civitai(
    model_id: str,
    model_type: str,
    comfy_dir: str | Path,
    manual_token: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[bool, str, Path | None]:
    """Descarga un modelo o LoRA desde CivitAI reportando progreso en vivo."""
    model_id = (model_id or "").strip()
    if not model_id:
        return False, "Ingresa un ID de modelo válido.", None

    token = resolve_civitai_token(manual_token)
    if not token:
        return (
            False,
            "Falta CIVITAI_TOKEN. Agrégalo en el campo Token, variable de entorno o secretos de Colab.",
            None,
        )

    folder = get_models_folder(comfy_dir, model_type)
    url = f"https://civitai.com/api/download/models/{model_id}?token={token}"

    try:
        with requests.get(url, stream=True, allow_redirects=True, timeout=60) as resp:
            resp.raise_for_status()
            server_host = urlparse(resp.url).netloc or urlparse(url).netloc
            filename = _extract_filename(resp.headers.get("content-disposition"), model_id)
            dest = folder / filename
            total_bytes = int(resp.headers.get("content-length") or 0)
            downloaded = 0
            start_time = time.monotonic()

            if progress_cb:
                progress_cb(0.0, f"Descargando {filename} desde {server_host}...")

            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    elapsed = max(time.monotonic() - start_time, 0.001)
                    mb_done = downloaded / (1024 * 1024)
                    speed_mbs = mb_done / elapsed
                    if total_bytes > 0:
                        ratio = min(downloaded / total_bytes, 1.0)
                        mb_total = total_bytes / (1024 * 1024)
                        if progress_cb:
                            progress_cb(
                                ratio,
                                f"{filename} | {mb_done:.1f} / {mb_total:.1f} MB | {speed_mbs:.1f} MB/s | {server_host}",
                            )
                    elif progress_cb:
                        progress_cb(
                            0.5,
                            f"{filename} | {mb_done:.1f} MB | {speed_mbs:.1f} MB/s | {server_host}",
                        )

        if dest.exists() and dest.stat().st_size > 1_000_000:
            mb_final = dest.stat().st_size / (1024 * 1024)
            return True, f"✅ Listo: {filename} ({mb_final:.1f} MB) guardado en {dest}", dest

        return False, f"❌ El archivo descargado parece demasiado pequeño o incompleto: {dest}", None
    except Exception as exc:
        return False, f"❌ Error en la descarga: {exc}", None
