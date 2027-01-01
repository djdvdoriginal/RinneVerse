"""Cliente HTTP/WebSocket para controlar ComfyUI en segundo plano desde RinneVerse."""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.parse
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image

try:
    import websocket  # type: ignore
except ImportError:
    websocket = None


class ComfyClient:
    """Gestiona comunicación API y WebSocket (preview en vivo) con ComfyUI."""

    def __init__(self, base_url: str = "http://127.0.0.1:8188", comfy_dir: str | Path = "./ComfyUI") -> None:
        self.base_url = base_url.rstrip("/")
        self.comfy_dir = Path(comfy_dir)
        self.client_id = str(uuid.uuid4())

    @property
    def ws_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://") :] + f"/ws?clientId={self.client_id}"
        return "ws://" + self.base_url.replace("http://", "") + f"/ws?clientId={self.client_id}"

    def is_alive(self, timeout: float = 1.5) -> bool:
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    def free_memory(self) -> tuple[bool, str]:
        """Solicita a ComfyUI descargar modelos y liberar VRAM (clave antes de Wan 2.2 en T4)."""
        try:
            r = requests.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=15,
            )
            r.raise_for_status()
            return True, "VRAM liberada en ComfyUI."
        except Exception as exc:
            return False, f"No se pudo liberar VRAM: {exc}"

    def interrupt(self, prompt_id: str | None = None) -> bool:
        """Interrumpe la generación actual (usado por Skip y Stop)."""
        try:
            payload = {"prompt_id": prompt_id} if prompt_id else {}
            r = requests.post(f"{self.base_url}/interrupt", json=payload, timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def list_checkpoints(self) -> list[str]:
        items = self._list_from_object_info("CheckpointLoaderSimple", "ckpt_name")
        if items:
            return items
        return self._list_local_files(self.comfy_dir / "models" / "checkpoints")

    def list_loras(self) -> list[str]:
        items = self._list_from_object_info("LoraLoader", "lora_name")
        if items:
            return items
        return self._list_local_files(self.comfy_dir / "models" / "loras")

    def _list_from_object_info(self, node_name: str, field_name: str) -> list[str]:
        try:
            r = requests.get(f"{self.base_url}/object_info/{node_name}", timeout=5)
            if r.status_code != 200:
                return []
            data = r.json()
            required = data.get(node_name, {}).get("input", {}).get("required", {})
            choices = required.get(field_name, [[]])[0]
            if isinstance(choices, list):
                return sorted(str(c) for c in choices)
        except Exception:
            pass
        return []

    def _list_local_files(self, folder: Path) -> list[str]:
        if not folder.exists():
            return []
        exts = {".safetensors", ".ckpt", ".pt", ".gguf"}
        files = [
            str(p.relative_to(folder))
            for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in exts
        ]
        return sorted(files)

    def upload_image(self, image_path: str | Path, overwrite: bool = True) -> str:
        """Sube una imagen local a la carpeta input/ de ComfyUI y devuelve su nombre."""
        path = Path(image_path)
        with open(path, "rb") as f:
            files = {"image": (path.name, f, "image/png")}
            data = {"overwrite": "true" if overwrite else "false"}
            r = requests.post(f"{self.base_url}/upload/image", files=files, data=data, timeout=30)
            r.raise_for_status()
            payload = r.json()
            return payload.get("name", path.name)

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        payload = {"prompt": workflow, "client_id": self.client_id}
        r = requests.post(f"{self.base_url}/prompt", json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI no devolvió prompt_id: {data}")
        return prompt_id

    def fetch_view_bytes(self, filename: str, subfolder: str = "", folder_type: str = "output") -> bytes:
        params = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": folder_type}
        )
        r = requests.get(f"{self.base_url}/view?{params}", timeout=60)
        r.raise_for_status()
        return r.content

    def get_history(self, prompt_id: str) -> dict[str, Any]:
        r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=15)
        r.raise_for_status()
        return r.json().get(prompt_id, {})

    def run_workflow(
        self,
        workflow: dict[str, Any],
        on_preview: Callable[[Image.Image], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        stop_event: threading.Event | None = None,
        skip_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Ejecuta un workflow en ComfyUI escuchando previews y progreso por WebSocket.

        Devuelve una lista de archivos de salida con llaves:
        ``kind`` ('image' | 'video'), ``filename``, ``subfolder``, ``type``, ``bytes``.
        """
        prompt_id = self.queue_prompt(workflow)
        current_node = ""
        aborted = False
        interrupt_sent = False

        if websocket is not None:
            ws = websocket.create_connection(self.ws_url, timeout=10)
            ws.settimeout(0.25)
            try:
                while True:
                    if not interrupt_sent and (
                        (stop_event and stop_event.is_set()) or (skip_event and skip_event.is_set())
                    ):
                        self.interrupt(prompt_id)
                        interrupt_sent = True
                        aborted = True
                    try:
                        msg = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        if interrupt_sent:
                            break
                        continue
                    except Exception:
                        break

                    if isinstance(msg, bytes):
                        # Encabezado binario de ComfyUI: 4 bytes tipo + 4 bytes formato de imagen
                        if on_preview and not interrupt_sent and len(msg) > 8:
                            event_type = int.from_bytes(msg[0:4], "big")
                            if event_type == 1:  # PREVIEW_IMAGE
                                try:
                                    img = Image.open(BytesIO(msg[8:])).convert("RGB")
                                    on_preview(img)
                                except Exception:
                                    pass
                        continue

                    try:
                        data = json.loads(msg)
                    except json.JSONDecodeError:
                        continue

                    msg_type = data.get("type")
                    payload = data.get("data", {})

                    if msg_type == "execution_interrupted":
                        if payload.get("prompt_id") == prompt_id:
                            aborted = True
                            break
                    elif msg_type == "executing":
                        if payload.get("prompt_id") == prompt_id:
                            node = payload.get("node")
                            if node is None:
                                break
                            current_node = str(node)
                            if on_progress:
                                on_progress(0, 0, current_node)
                    elif msg_type == "progress":
                        if payload.get("prompt_id") == prompt_id and on_progress:
                            val = int(payload.get("value", 0))
                            max_val = int(payload.get("max", 0))
                            on_progress(val, max_val, current_node)
                    elif msg_type == "execution_error":
                        if payload.get("prompt_id") == prompt_id:
                            err_msg = payload.get("exception_message") or str(payload)
                            raise RuntimeError(f"Error en ComfyUI: {err_msg}")
            finally:
                try:
                    ws.close()
                except Exception:
                    pass
        else:
            # Respaldo sin websocket-client: polling a /history
            while True:
                if (stop_event and stop_event.is_set()) or (skip_event and skip_event.is_set()):
                    self.interrupt(prompt_id)
                    aborted = True
                    break
                hist = self.get_history(prompt_id)
                if hist:
                    break
                time.sleep(0.5)

        if aborted:
            return []

        hist = self.get_history(prompt_id)
        outputs = hist.get("outputs", {})
        results: list[dict[str, Any]] = []
        for node_output in outputs.values():
            for img_info in node_output.get("images", []):
                raw = self.fetch_view_bytes(
                    img_info["filename"],
                    img_info.get("subfolder", ""),
                    img_info.get("type", "output"),
                )
                results.append({"kind": "image", **img_info, "bytes": raw})
            for vid_info in node_output.get("gifs", []):
                raw = self.fetch_view_bytes(
                    vid_info["filename"],
                    vid_info.get("subfolder", ""),
                    vid_info.get("type", "output"),
                )
                results.append({"kind": "video", **vid_info, "bytes": raw})
        return results


def resolve_seed(seed: int) -> int:
    """Si seed es negativo o None, genera una aleatoria válida."""
    if seed is None or int(seed) < 0:
        return random.randint(1, 2**48 - 1)
    return int(seed)


def build_sdxl_workflow(
    *,
    positive: str,
    negative: str,
    main_checkpoint: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    seed: int,
    clip_skip: int = 1,
    two_stage: bool = False,
    stage1_checkpoint: str = "",
    switch_step: int = 6,
    loras: list[tuple[bool, str, float]] | None = None,
    face_image_name: str | None = None,
    face_image_names: list[str] | None = None,
    instantid_weight: float = 0.75,
    instantid_controlnet_weight: float = 0.35,
    faceid_weight: float = 0.60,
    freeu_enabled: bool = False,
    freeu_b1: float = 1.01,
    freeu_b2: float = 1.02,
    freeu_s1: float = 0.99,
    freeu_s2: float = 0.95,
) -> tuple[dict[str, Any], int]:
    """Construye un grafo API de ComfyUI para SDXL (1 o 2 etapas, LoRAs, InstantID + FaceID opcional)."""
    actual_seed = resolve_seed(seed)
    wf: dict[str, Any] = {}
    node_id = 1

    def add_node(class_type: str, inputs: dict[str, Any], title: str = "") -> str:
        nonlocal node_id
        nid = str(node_id)
        node_id += 1
        entry: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if title:
            entry["_meta"] = {"title": title}
        wf[nid] = entry
        return nid

    def attach_loras(model_ref: list[Any], clip_ref: list[Any]) -> tuple[list[Any], list[Any]]:
        for enabled, lora_name, weight in loras or []:
            if enabled and lora_name and lora_name != "(Ninguno)":
                nid = add_node(
                    "LoraLoader",
                    {
                        "model": model_ref,
                        "clip": clip_ref,
                        "lora_name": lora_name,
                        "strength_model": float(weight),
                        "strength_clip": float(weight),
                    },
                    title=f"LoRA: {lora_name}",
                )
                model_ref = [nid, 0]
                clip_ref = [nid, 1]
        return model_ref, clip_ref

    def apply_identity(
        model_ref: list[Any],
        pos_ref: list[Any],
        neg_ref: list[Any],
        face_img_ref: list[Any],
    ) -> tuple[list[Any], list[Any], list[Any]]:
        # InstantID va primero y FaceID Plus v2 después (evita quemar las atenciones).
        if instantid_weight > 0:
            iid_model = add_node(
                "InstantIDModelLoader",
                {"instantid_file": "ip-adapter.bin"},
                title="InstantID Model",
            )
            iid_face = add_node(
                "InstantIDFaceAnalysis",
                {"provider": "CPU"},
                title="InstantID Face Analysis (CPU)",
            )
            iid_cn = add_node(
                "ControlNetLoader",
                {"control_net_name": "diffusion_pytorch_model.safetensors"},
                title="InstantID ControlNet",
            )
            iid_apply = add_node(
                "ApplyInstantIDAdvanced",
                {
                    "instantid": [iid_model, 0],
                    "insightface": [iid_face, 0],
                    "control_net": [iid_cn, 0],
                    "image": face_img_ref,
                    "model": model_ref,
                    "positive": pos_ref,
                    "negative": neg_ref,
                    "ip_weight": float(instantid_weight),
                    "cn_strength": float(instantid_controlnet_weight),
                    "start_at": 0.0,
                    "end_at": 1.0,
                    "noise": 0.0,
                    "combine_embeds": "average",
                },
                title="Apply InstantID (Advanced)",
            )
            model_ref = [iid_apply, 0]
            pos_ref = [iid_apply, 1]
            neg_ref = [iid_apply, 2]

        if faceid_weight > 0:
            faceid_loader = add_node(
                "IPAdapterUnifiedLoaderFaceID",
                {
                    "model": model_ref,
                    "preset": "FACEID PLUS V2",
                    "lora_strength": float(faceid_weight),
                    "provider": "CPU",
                },
                title="FaceID Plus v2 Loader (CPU)",
            )
            faceid_apply = add_node(
                "IPAdapterFaceID",
                {
                    "model": [faceid_loader, 0],
                    "ipadapter": [faceid_loader, 1],
                    "image": face_img_ref,
                    "weight": float(faceid_weight),
                    "weight_faceidv2": float(faceid_weight),
                    "weight_type": "linear",
                    "combine_embeds": "average",
                    "start_at": 0.0,
                    "end_at": 1.0,
                    "embeds_scaling": "V only",
                },
                title="Apply FaceID Plus v2",
            )
            model_ref = [faceid_apply, 0]

        return model_ref, pos_ref, neg_ref

    latent_id = add_node(
        "EmptyLatentImage",
        {"width": int(width), "height": int(height), "batch_size": 1},
        title="Empty Latent",
    )

    all_face_names = list(face_image_names or [])
    if face_image_name and face_image_name not in all_face_names:
        all_face_names.insert(0, face_image_name)

    face_img_ref: list[Any] | None = None
    if all_face_names:
        first_id = add_node("LoadImage", {"image": all_face_names[0]}, title="Foto de Rostro 1")
        face_img_ref = [first_id, 0]
        for idx, extra_name in enumerate(all_face_names[1:], start=2):
            extra_id = add_node("LoadImage", {"image": extra_name}, title=f"Foto de Rostro {idx}")
            batch_id = add_node(
                "ImageBatch",
                {"image1": face_img_ref, "image2": [extra_id, 0]},
                title=f"Faceset Batch {idx}",
            )
            face_img_ref = [batch_id, 0]

    if two_stage and stage1_checkpoint:
        split = max(1, min(int(switch_step), int(steps) - 1))
        # Ejecuta Etapa 1 completamente antes de cargar Etapa 2 (evita doble checkpoint simultáneo en RAM).
        ckpt1_id = add_node(
            "CheckpointLoaderSimple",
            {"ckpt_name": stage1_checkpoint},
            title="Checkpoint Etapa 1 (Pose/Concepto)",
        )
        s1_model, s1_clip = attach_loras([ckpt1_id, 0], [ckpt1_id, 1])
        if int(clip_skip) > 1:
            cs1_id = add_node(
                "CLIPSetLastLayer",
                {"clip": s1_clip, "stop_at_clip_layer": -int(clip_skip)},
                title=f"CLIP Skip S1 {clip_skip}",
            )
            s1_clip = [cs1_id, 0]
        s1_pos = [
            add_node("CLIPTextEncode", {"text": positive, "clip": s1_clip}, title="S1 Positive"),
            0,
        ]
        s1_neg = [
            add_node("CLIPTextEncode", {"text": negative, "clip": s1_clip}, title="S1 Negative"),
            0,
        ]
        stage1_sampler = add_node(
            "KSamplerAdvanced",
            {
                "add_noise": "enable",
                "noise_seed": actual_seed,
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "model": s1_model,
                "positive": s1_pos,
                "negative": s1_neg,
                "latent_image": [latent_id, 0],
                "start_at_step": 0,
                "end_at_step": split,
                "return_with_leftover_noise": "enable",
            },
            title="Etapa 1: Concepto / Pose",
        )

        # Ahora carga Etapa 2 (Realista) + Identidad
        ckpt_main_id = add_node(
            "CheckpointLoaderSimple",
            {"ckpt_name": main_checkpoint},
            title="Checkpoint Principal / Etapa 2",
        )
        main_model, main_clip = attach_loras([ckpt_main_id, 0], [ckpt_main_id, 1])
        if int(clip_skip) > 1:
            cs_id = add_node(
                "CLIPSetLastLayer",
                {"clip": main_clip, "stop_at_clip_layer": -int(clip_skip)},
                title=f"CLIP Skip {clip_skip}",
            )
            main_clip = [cs_id, 0]
        main_pos = [
            add_node("CLIPTextEncode", {"text": positive, "clip": main_clip}, title="Positive Prompt"),
            0,
        ]
        main_neg = [
            add_node("CLIPTextEncode", {"text": negative, "clip": main_clip}, title="Negative Prompt"),
            0,
        ]
        if face_img_ref is not None:
            main_model, main_pos, main_neg = apply_identity(main_model, main_pos, main_neg, face_img_ref)
        if freeu_enabled:
            freeu_id = add_node(
                "FreeU_V2",
                {
                    "model": main_model,
                    "b1": float(freeu_b1),
                    "b2": float(freeu_b2),
                    "s1": float(freeu_s1),
                    "s2": float(freeu_s2),
                },
                title="FreeU_V2",
            )
            main_model = [freeu_id, 0]

        final_sampler = add_node(
            "KSamplerAdvanced",
            {
                "add_noise": "disable",
                "noise_seed": actual_seed,
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "model": main_model,
                "positive": main_pos,
                "negative": main_neg,
                "latent_image": [stage1_sampler, 0],
                "start_at_step": split,
                "end_at_step": int(steps),
                "return_with_leftover_noise": "disable",
            },
            title="Etapa 2: Realismo / Rostro",
        )
    else:
        # Checkpoint único (modo normal)
        ckpt_main_id = add_node(
            "CheckpointLoaderSimple",
            {"ckpt_name": main_checkpoint},
            title="Checkpoint Principal / Etapa 2",
        )
        main_model, main_clip = attach_loras([ckpt_main_id, 0], [ckpt_main_id, 1])
        if int(clip_skip) > 1:
            cs_id = add_node(
                "CLIPSetLastLayer",
                {"clip": main_clip, "stop_at_clip_layer": -int(clip_skip)},
                title=f"CLIP Skip {clip_skip}",
            )
            main_clip = [cs_id, 0]
        main_pos = [
            add_node("CLIPTextEncode", {"text": positive, "clip": main_clip}, title="Positive Prompt"),
            0,
        ]
        main_neg = [
            add_node("CLIPTextEncode", {"text": negative, "clip": main_clip}, title="Negative Prompt"),
            0,
        ]
        if face_img_ref is not None:
            main_model, main_pos, main_neg = apply_identity(main_model, main_pos, main_neg, face_img_ref)
        if freeu_enabled:
            freeu_id = add_node(
                "FreeU_V2",
                {
                    "model": main_model,
                    "b1": float(freeu_b1),
                    "b2": float(freeu_b2),
                    "s1": float(freeu_s1),
                    "s2": float(freeu_s2),
                },
                title="FreeU_V2",
            )
            main_model = [freeu_id, 0]

        final_sampler = add_node(
            "KSampler",
            {
                "seed": actual_seed,
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": main_model,
                "positive": main_pos,
                "negative": main_neg,
                "latent_image": [latent_id, 0],
            },
            title="KSampler SDXL",
        )

    vae_decode_id = add_node(
        "VAEDecode",
        {"samples": [final_sampler, 0], "vae": [ckpt_main_id, 2]},
        title="VAE Decode",
    )
    add_node(
        "PreviewImage",
        {"images": [vae_decode_id, 0]},
        title="Preview Image (sin duplicar en ComfyUI/output)",
    )
    return wf, actual_seed


def build_wan_i2v_workflow(
    *,
    image_name: str,
    positive: str,
    negative: str,
    width: int = 480,
    height: int = 704,
    length: int = 33,
    fps: int = 16,
    steps: int = 6,
    cfg: float = 1.0,
    seed: int = -1,
    shift: float = 5.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    high_unet: str = "wan22RemixT2VI2V_i2vHighV30-Q3_K_M.gguf",
    low_unet: str = "wan22RemixT2VI2V_i2vLowV30-Q3_K_M.gguf",
    clip_gguf: str = "umt5-xxl-encoder-Q4_K_M.gguf",
    vae_name: str = "wan_2.1_vae.safetensors",
    clip_vision_name: str = "clip_vision_h.safetensors",
) -> tuple[dict[str, Any], int]:
    """Construye el workflow API de Wan 2.2 Remix v3 I2V (High/Low GGUF) sin Set/Get nodes."""
    actual_seed = resolve_seed(seed)
    total_steps = max(2, int(steps))
    split_step = max(1, total_steps // 2)
    wf: dict[str, Any] = {}
    node_id = 1

    def add_node(class_type: str, inputs: dict[str, Any], title: str = "") -> str:
        nonlocal node_id
        nid = str(node_id)
        node_id += 1
        entry: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if title:
            entry["_meta"] = {"title": title}
        wf[nid] = entry
        return nid

    img_id = add_node("LoadImage", {"image": image_name}, title="Input Image")
    high_id = add_node("UnetLoaderGGUF", {"unet_name": high_unet}, title="High Noise UNet (GGUF)")
    low_id = add_node("UnetLoaderGGUF", {"unet_name": low_unet}, title="Low Noise UNet (GGUF)")
    high_ms = add_node("ModelSamplingSD3", {"model": [high_id, 0], "shift": float(shift)}, title="High Shift")
    low_ms = add_node("ModelSamplingSD3", {"model": [low_id, 0], "shift": float(shift)}, title="Low Shift")

    clip_id = add_node("CLIPLoaderGGUF", {"clip_name": clip_gguf, "type": "wan"}, title="UMT5-XXL GGUF")
    vae_id = add_node("VAELoader", {"vae_name": vae_name}, title="Wan VAE")
    cv_loader = add_node("CLIPVisionLoader", {"clip_name": clip_vision_name}, title="CLIP Vision H")
    cv_enc = add_node(
        "CLIPVisionEncode",
        {"clip_vision": [cv_loader, 0], "image": [img_id, 0], "crop": "center"},
        title="CLIP Vision Encode",
    )

    pos_id = add_node("CLIPTextEncode", {"text": positive, "clip": [clip_id, 0]}, title="Positive Prompt")
    neg_id = add_node("CLIPTextEncode", {"text": negative, "clip": [clip_id, 0]}, title="Negative Prompt")

    i2v_id = add_node(
        "WanImageToVideo",
        {
            "positive": [pos_id, 0],
            "negative": [neg_id, 0],
            "vae": [vae_id, 0],
            "clip_vision_output": [cv_enc, 0],
            "start_image": [img_id, 0],
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "batch_size": 1,
        },
        title="WanImageToVideo",
    )

    ks_high = add_node(
        "KSamplerAdvanced",
        {
            "model": [high_ms, 0],
            "add_noise": "enable",
            "noise_seed": actual_seed,
            "steps": total_steps,
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": [i2v_id, 0],
            "negative": [i2v_id, 1],
            "latent_image": [i2v_id, 2],
            "start_at_step": 0,
            "end_at_step": split_step,
            "return_with_leftover_noise": "enable",
        },
        title="KSampler High Noise",
    )
    ks_low = add_node(
        "KSamplerAdvanced",
        {
            "model": [low_ms, 0],
            "add_noise": "disable",
            "noise_seed": actual_seed,
            "steps": total_steps,
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": [i2v_id, 0],
            "negative": [i2v_id, 1],
            "latent_image": [ks_high, 0],
            "start_at_step": split_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
        },
        title="KSampler Low Noise",
    )

    decode_id = add_node("VAEDecode", {"samples": [ks_low, 0], "vae": [vae_id, 0]}, title="VAE Decode")
    add_node(
        "VHS_VideoCombine",
        {
            "images": [decode_id, 0],
            "frame_rate": int(fps),
            "loop_count": 0,
            "filename_prefix": "RinneVerse/wan_i2v",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 17,
            "save_metadata": True,
            "trim_to_audio": False,
            "pingpong": False,
            "save_output": False,
        },
        title="Video Combine",
    )
    return wf, actual_seed


def load_and_patch_wan_workflow(
    template_path: str | Path,
    *,
    image_name: str,
    positive: str,
    negative: str,
    width: int,
    height: int,
    length: int,
    fps: int,
    steps: int,
    cfg: float,
    seed: int,
) -> tuple[dict[str, Any], int]:
    """Carga un workflow API de Wan 2.2 (exportado desde ComfyUI) y actualiza sus parámetros."""
    actual_seed = resolve_seed(seed)
    data = json.loads(Path(template_path).read_text(encoding="utf-8"))

    if "nodes" in data and isinstance(data["nodes"], list):
        raise ValueError(
            "El archivo de workflow está en formato UI (nodos visuales). "
            "Expórtalo desde ComfyUI con 'Save (API Format)' y guárdalo en workflows/wan22_i2v_api.json."
        )

    for node in data.values():
        ctype = node.get("class_type", "")
        inputs = node.get("inputs", {})
        title = (node.get("_meta", {}).get("title") or "").lower()

        if ctype == "LoadImage":
            inputs["image"] = image_name
        elif ctype == "CLIPTextEncode":
            if "neg" in title:
                inputs["text"] = negative
            else:
                inputs["text"] = positive
        elif ctype == "WanImageToVideo":
            inputs["width"] = int(width)
            inputs["height"] = int(height)
            inputs["length"] = int(length)
        elif ctype == "KSamplerAdvanced":
            inputs["steps"] = int(steps)
            inputs["cfg"] = float(cfg)
            inputs["noise_seed"] = actual_seed
        elif ctype == "VHS_VideoCombine":
            inputs["frame_rate"] = int(fps)
            inputs["filename_prefix"] = "RinneVerse/wan_i2v"

    return data, actual_seed
