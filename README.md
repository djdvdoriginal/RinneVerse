# RinneVerse

Estudio creativo unificado en **Gradio** diseñado para correr **ComfyUI** en segundo plano (sin ngrok), tanto en **local** como en **Google Colab (T4)**.

## Pestañas incluidas
1. **Primer Frame (SDXL):** Generación T2I con presets de calidad (`Faster` 17 / `Speed` 30 / `Quality` 60), modo opcional de **2 etapas** (Pose/Concepto → Realista) con selector exacto de paso de cambio, foto de rostro opcional (**InstantID + FaceID Plus v2**), 5 slots de LoRA (`-10.0` a `10.0`), galería con **Usar Seed** y **Enviar a I2V**.
2. **I2V (Wan 2.2):** Preparado para recibir imágenes desde la galería de Primer Frame y enviarlas al backend de ComfyUI.
3. **Descargador CivitAI:** Descarga checkpoints y LoRAs con progreso en vivo sin detener la app.

## Uso local
```bash
pip install -r requirements.txt
python launch.py
```

## Uso en Google Colab (GPU T4)
```python
import os
from google.colab import userdata

# Pasa tu secreto CIVITAI_TOKEN al proceso de launch.py
try:
    os.environ["CIVITAI_TOKEN"] = userdata.get("CIVITAI_TOKEN") or ""
except Exception:
    pass

!git clone https://github.com/djdvdoriginal/RinneVerse.git /content/RinneVerse
%cd /content/RinneVerse
!python launch.py --share
```

> `launch.py` detecta Google Colab automáticamente: clona **ComfyUI** en `/content/RinneVerse/ComfyUI`, instala dependencias, lo arranca en segundo plano (sin ngrok) y abre Gradio con enlace público `gradio.live`.
> Si agregas el secreto `CIVITAI_TOKEN` en Colab, el descargador lo detecta automáticamente.
