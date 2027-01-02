"""Interfaz Gradio unificada de RinneVerse (T2I SDXL + I2V Wan 2.2 + Descargador CivitAI)."""

from __future__ import annotations

import html
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageDraw

from comfy_client import (
    ComfyClient,
    build_sdxl_workflow,
    build_wan_i2v_workflow,
    load_and_patch_wan_workflow,
    resolve_seed,
)
from downloader import (
    download_direct_url,
    download_from_civitai,
    get_models_folder,
    resolve_civitai_token,
)

QUALITY_PRESETS: dict[str, int] = {
    "Faster (17 steps)": 17,
    "Speed (30 steps)": 30,
    "Quality (60 steps)": 60,
}

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "1:1 — 1024 × 1024 (Cuadrada)": (1024, 1024),
    "9:16 — 720 × 1280 (Vertical / Móvil)": (720, 1280),
    "4:7 — 768 × 1344 (Vertical SDXL)": (768, 1344),
    "2:3 — 832 × 1216 (Vertical SDXL)": (832, 1216),
    "3:4 — 896 × 1152 (Retrato SDXL)": (896, 1152),
    "4:5 — 896 × 1088 (Instagram)": (896, 1088),
    "5:4 — 1088 × 896 (Horizontal suave)": (1088, 896),
    "4:3 — 1152 × 896 (Clásica)": (1152, 896),
    "3:2 — 1216 × 832 (Horizontal SDXL)": (1216, 832),
    "7:4 — 1344 × 768 (Panorámica SDXL)": (1344, 768),
    "16:9 — 1280 × 720 (Panorámica HD)": (1280, 720),
    "21:9 — 1536 × 640 (Ultrawide)": (1536, 640),
    "9:21 — 640 × 1536 (Ultra vertical)": (640, 1536),
    "480 × 704 (Vertical I2V T4)": (480, 704),
    "704 × 480 (Horizontal I2V T4)": (704, 480),
}

SAMPLERS = ["dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "euler", "euler_ancestral", "ddim"]
SCHEDULERS = ["karras", "normal", "simple", "exponential", "sgm_uniform"]
NUM_LORA_SLOTS = 5
CUSTOM_CSS = """
/* Oculta el botón Compartir de las galerías */
button[aria-label*="Share" i],
button[title*="Share" i],
button[aria-label*="Compartir" i],
button[title*="Compartir" i] {
    display: none !important;
}
/* Evita el glitch de cerrar la vista previa mientras está en pantalla completa */
:fullscreen button[aria-label="Close"],
:fullscreen button[title="Close"],
:fullscreen button[aria-label="Cerrar"],
:fullscreen button[title="Cerrar"],
:-webkit-full-screen button[aria-label="Close"],
:-webkit-full-screen button[title="Close"],
body.rv-fs .preview button[aria-label="Close"],
body.rv-fs .preview button[title="Close"],
body.rv-fs .icon-button-wrapper button[aria-label="Close"],
body.rv-fs .icon-button-wrapper button[title="Close"],
.icon-button-wrapper:has(button[aria-label*="Exit" i]) button[aria-label="Close"],
.icon-button-wrapper:has(button[title*="Exit" i]) button[title="Close"],
.icon-buttons:has(button[aria-label*="Exit" i]) button[aria-label="Close"],
.icon-buttons:has(button[title*="Exit" i]) button[title="Close"],
.icon-button-wrapper:has(button[aria-label*="Salir" i]) button[aria-label*="Cerrar" i],
.icon-button-wrapper:has(button[aria-label*="Exit" i]) .icon-button:last-child,
.preview:has(button[aria-label*="Exit" i]) button[aria-label="Close"] {
    display: none !important;
}
/* Prompt Generator (Danbooru tags con tooltip en ?) */
.sf-tag-board {
    display: flex;
    flex-direction: column;
    gap: 12px;
    max-height: 620px;
    overflow-y: auto;
    padding: 4px 6px 24px 2px;
}
.sf-tag-cat {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 10px 12px;
    background: rgba(128, 128, 128, 0.05);
}
.sf-tag-cat summary {
    cursor: pointer;
    font-weight: 600;
    font-size: 0.95rem;
    margin-bottom: 8px;
    user-select: none;
}
.sf-tag-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
}
.sf-tag-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(30, 41, 59, 0.45);
    padding: 3px 8px 3px 10px;
    transition: border-color 0.15s, background 0.15s, transform 0.08s;
}
.sf-tag-chip:hover {
    border-color: rgba(244, 114, 182, 0.75);
}
.sf-tag-chip.active {
    background: rgba(219, 39, 119, 0.32);
    border-color: rgba(244, 114, 182, 0.95);
}
.sf-neg-chip.active {
    background: rgba(220, 38, 38, 0.32);
    border-color: rgba(248, 113, 113, 0.95);
}
.sf-tag-btn {
    background: transparent;
    border: none;
    color: inherit;
    font-size: 0.84rem;
    line-height: 1.25;
    cursor: pointer;
    padding: 0;
    white-space: nowrap;
    flex-shrink: 0;
}
.sf-tag-help {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    font-size: 0.68rem;
    font-weight: 700;
    color: #e2e8f0;
    background: rgba(148, 163, 184, 0.35);
    cursor: help;
    user-select: none;
    flex-shrink: 0;
}
.sf-tag-help:hover {
    background: rgba(244, 114, 182, 0.85);
    color: #fff;
}
.sf-tag-help::after {
    content: attr(data-tip);
    position: absolute;
    bottom: calc(100% + 7px);
    left: 50%;
    transform: translateX(-50%);
    min-width: 180px;
    max-width: 260px;
    padding: 7px 10px;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.97);
    color: #f8fafc;
    font-size: 0.76rem;
    font-weight: 400;
    line-height: 1.35;
    white-space: normal;
    text-align: left;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    border: 1px solid rgba(244, 114, 182, 0.4);
    pointer-events: none;
    opacity: 0;
    visibility: hidden;
    transition: opacity 0.12s;
    z-index: 9999;
}
.sf-tag-help:hover::after {
    opacity: 1;
    visibility: visible;
}
.sf-block-title {
    font-weight: 700;
    font-size: 0.92rem;
    margin: 4px 0 6px;
    opacity: 0.92;
}
.sf-weight-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    max-height: 240px;
    overflow-y: auto;
    padding: 4px 2px;
}
.sf-weight-empty {
    font-size: 0.82rem;
    opacity: 0.65;
    padding: 4px 2px;
}
.sf-weight-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 4px 8px;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: rgba(30, 41, 59, 0.35);
    font-size: 0.83rem;
}
.sf-weight-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex: 1;
}
.sf-weight-controls {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    flex-shrink: 0;
}
.sf-w-btn, .sf-w-del {
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(15, 23, 42, 0.55);
    color: inherit;
    border-radius: 6px;
    width: 22px;
    height: 22px;
    line-height: 1;
    font-size: 0.82rem;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
}
.sf-w-btn:hover {
    border-color: rgba(244, 114, 182, 0.85);
}
.sf-w-del:hover {
    border-color: rgba(248, 113, 113, 0.9);
    color: #fca5a5;
}
.sf-w-val {
    min-width: 28px;
    text-align: center;
    font-variant-numeric: tabular-nums;
    font-size: 0.8rem;
}
"""
CUSTOM_JS = """
() => {
  const syncFullscreen = () => {
    const fs = !!(document.fullscreenElement || document.webkitFullscreenElement);
    document.body.classList.toggle('rv-fs', fs);
    const roots = document.querySelectorAll('.preview, .icon-button-wrapper, .icon-buttons');
    roots.forEach((el) => {
      el.querySelectorAll('button').forEach((btn) => {
        const label = ((btn.getAttribute('aria-label') || '') + ' ' + (btn.getAttribute('title') || '')).toLowerCase();
        if (label.includes('share') || label.includes('compartir')) {
          btn.style.display = 'none';
        } else if (label.includes('close') || label.includes('cerrar')) {
          btn.style.display = fs ? 'none' : '';
        }
      });
    });
  };
  document.addEventListener('fullscreenchange', syncFullscreen);
  document.addEventListener('webkitfullscreenchange', syncFullscreen);
  new MutationObserver(syncFullscreen).observe(document.body, { childList: true, subtree: true });
  const BLOCK_ORDER = ['calidad', 'sujeto', 'accion', 'secundario', 'lugar'];
  const CUSTOM_IDS = [
    'sf-pg-custom-calidad',
    'sf-pg-custom-sujeto',
    'sf-pg-custom-accion',
    'sf-pg-custom-secundario',
    'sf-pg-custom-lugar',
    'sf-pg-custom-extras',
  ];

  const state = (window._sfPgState = window._sfPgState || { selected: [], negSelected: [] });

  const getFieldEl = (containerId) =>
    document.querySelector(
      `#${containerId} textarea:not([aria-hidden="true"]), #${containerId} textarea, #${containerId} input[type="text"], #${containerId} input:not([type])`
    );

  const emitText = (el, val) => {
    if (!el) return;
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
    if (setter) {
      setter.call(el, val);
    } else {
      el.value = val;
    }
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  };

  const getCustomVal = (block) => {
    const el = getFieldEl(`sf-pg-custom-${block}`);
    return el ? el.value.trim().replace(/^,+|,+$/g, '').trim() : '';
  };

  const formatTag = (item) => {
    const w = Number(item.weight || 1.0);
    if (Math.abs(w - 1.0) < 0.01) return item.tag;
    return `(${item.tag}:${w.toFixed(1)})`;
  };

  const escapeHtml = (s) =>
    String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  const syncChips = () => {
    const activeSet = new Set(state.selected.map((x) => x.tag.toLowerCase()));
    document.querySelectorAll('.sf-tag-chip').forEach((chip) => {
      const tag = (chip.getAttribute('data-tag') || '').toLowerCase();
      chip.classList.toggle('active', activeSet.has(tag));
    });
  };

  const renderWeights = () => {
    const box = document.querySelector('#sf-pg-weights');
    if (!box) return;
    if (!state.selected.length) {
      box.innerHTML = '<div class="sf-weight-empty">Selecciona tags para ajustar su peso (ej. 1.2) o quitarlos.</div>';
      return;
    }
    const ordered = [];
    BLOCK_ORDER.forEach((b) => {
      state.selected.forEach((item) => {
        if (item.block === b) ordered.push(item);
      });
    });
    box.innerHTML = ordered
      .map((item) => {
        const tagEsc = escapeHtml(item.tag);
        const wText = Number(item.weight || 1.0).toFixed(1);
        return (
          `<div class="sf-weight-row">` +
          `<span class="sf-weight-name" title="${tagEsc}">${tagEsc}</span>` +
          `<span class="sf-weight-controls">` +
          `<button type="button" class="sf-w-btn" data-action="dec" data-tag="${tagEsc}">-</button>` +
          `<span class="sf-w-val">${wText}</span>` +
          `<button type="button" class="sf-w-btn" data-action="inc" data-tag="${tagEsc}">+</button>` +
          `<button type="button" class="sf-w-del" data-action="del" data-tag="${tagEsc}" title="Quitar">×</button>` +
          `</span></div>`
        );
      })
      .join('');
  };

  const rebuildPrompt = () => {
    const parts = [];
    const byBlock = (b) => state.selected.filter((x) => x.block === b).map(formatTag);

    const cal = [...byBlock('calidad')];
    const calCustom = getCustomVal('calidad');
    if (calCustom) cal.push(calCustom);
    if (cal.length) parts.push(cal.join(', '));

    const suj = [];
    const sujCustom = getCustomVal('sujeto');
    if (sujCustom) suj.push(sujCustom);
    suj.push(...byBlock('sujeto'));
    if (suj.length) parts.push(suj.join(', '));

    const acc = [...byBlock('accion')];
    const accCustom = getCustomVal('accion');
    if (accCustom) acc.push(accCustom);
    if (acc.length) parts.push(acc.join(', '));

    const sec = [];
    const secCustom = getCustomVal('secundario');
    if (secCustom) sec.push(secCustom);
    sec.push(...byBlock('secundario'));
    if (sec.length) {
      const breakChk = document.querySelector('#sf-pg-break input[type="checkbox"]');
      if (breakChk && breakChk.checked && parts.length) {
        parts.push('BREAK');
      }
      parts.push(sec.join(', '));
    }

    const lug = [...byBlock('lugar')];
    const lugCustom = getCustomVal('lugar');
    if (lugCustom) lug.push(lugCustom);
    if (lug.length) parts.push(lug.join(', '));

    const extCustom = getCustomVal('extras');
    if (extCustom) parts.push(extCustom);

    const out = getFieldEl('sf-pg-output');
    emitText(out, parts.join(', '));
    syncChips();
    renderWeights();
  };

  window._sfPgClearTags = () => {
    state.selected = [];
    rebuildPrompt();
  };

  window._sfPgClearAll = () => {
    state.selected = [];
    CUSTOM_IDS.forEach((id) => {
      emitText(getFieldEl(id), '');
    });
    const breakChk = document.querySelector('#sf-pg-break input[type="checkbox"]');
    if (breakChk && breakChk.checked) {
      breakChk.click();
    }
    rebuildPrompt();
  };

  document.addEventListener('click', (e) => {
    const tagBtn = e.target.closest('.sf-tag-btn:not(.sf-neg-btn)');
    if (tagBtn) {
      e.preventDefault();
      const tag = (tagBtn.getAttribute('data-tag') || '').trim();
      const block = (tagBtn.getAttribute('data-block') || 'sujeto').trim();
      if (!tag) return;
      const idx = state.selected.findIndex((x) => x.tag.toLowerCase() === tag.toLowerCase());
      if (idx >= 0) {
        state.selected.splice(idx, 1);
      } else {
        state.selected.push({ tag, block, weight: 1.0 });
      }
      rebuildPrompt();
      return;
    }

    const negBtn = e.target.closest('.sf-neg-btn');
    if (negBtn) {
      e.preventDefault();
      const tag = (negBtn.getAttribute('data-tag') || '').trim();
      const ta = getFieldEl('sf-pg-neg-output');
      if (!tag) return;
      if (!state.negInitialized) {
        state.negInitialized = true;
        state.negSelected = getAllNegTags();
      }
      if (!Array.isArray(state.negSelected)) state.negSelected = [];
      const idx = state.negSelected.findIndex((t) => t.toLowerCase() === tag.toLowerCase());
      if (idx >= 0) {
        state.negSelected.splice(idx, 1);
      } else {
        state.negSelected.push(tag);
      }
      if (ta) {
        emitText(ta, state.negSelected.join(', '));
      }
      const activeSet = new Set(state.negSelected.map((t) => t.toLowerCase()));
      document.querySelectorAll('.sf-neg-chip').forEach((chip) => {
        chip.classList.toggle('active', activeSet.has((chip.getAttribute('data-tag') || '').toLowerCase()));
      });
      return;
    }

    const wBtn = e.target.closest('.sf-w-btn, .sf-w-del');
    if (wBtn) {
      e.preventDefault();
      const action = wBtn.getAttribute('data-action');
      const tag = (wBtn.getAttribute('data-tag') || '').trim().toLowerCase();
      const idx = state.selected.findIndex((x) => x.tag.toLowerCase() === tag);
      if (idx < 0) return;
      if (action === 'del') {
        state.selected.splice(idx, 1);
      } else if (action === 'inc') {
        state.selected[idx].weight = Math.min(2.0, Math.round((state.selected[idx].weight + 0.1) * 10) / 10);
      } else if (action === 'dec') {
        state.selected[idx].weight = Math.max(0.5, Math.round((state.selected[idx].weight - 0.1) * 10) / 10);
      }
      rebuildPrompt();
    }
  });

  window._sfPgClearNeg = () => {
    state.negSelected = [];
    emitText(getFieldEl('sf-pg-neg-output'), '');
    document.querySelectorAll('.sf-neg-chip.active').forEach((chip) => chip.classList.remove('active'));
  };

  let isRebuilding = false;
  document.addEventListener('input', (e) => {
    if (isRebuilding) return;
    if (CUSTOM_IDS.some((id) => e.target.closest(`#${id}`))) {
      isRebuilding = true;
      try {
        rebuildPrompt();
      } finally {
        isRebuilding = false;
      }
    } else if (e.target.closest('#sf-pg-search')) {
      const q = (e.target.value || '').trim().toLowerCase();
      document.querySelectorAll('.sf-tag-cat').forEach((cat) => {
        let visibleCount = 0;
        cat.querySelectorAll('.sf-tag-chip').forEach((chip) => {
          const hay = (chip.getAttribute('data-search') || '').toLowerCase();
          const show = !q || hay.includes(q);
          chip.style.display = show ? 'inline-flex' : 'none';
          if (show) visibleCount += 1;
        });
        cat.style.display = visibleCount > 0 ? '' : 'none';
        if (q && visibleCount > 0) cat.open = true;
      });
    }
  });

  document.addEventListener('change', (e) => {
    if (e.target.closest('#sf-pg-break')) {
      rebuildPrompt();
    }
  });

  const getAllNegTags = () => {
    const out = [];
    const seen = new Set();
    document.querySelectorAll('.sf-neg-btn').forEach((btn) => {
      const t = (btn.getAttribute('data-tag') || '').trim();
      const k = t.toLowerCase();
      if (t && !seen.has(k)) {
        seen.add(k);
        out.push(t);
      }
    });
    return out;
  };

  const syncNegUI = () => {
    const activeSet = new Set(state.negSelected.map((t) => t.toLowerCase()));
    document.querySelectorAll('.sf-neg-chip').forEach((chip) => {
      chip.classList.toggle('active', activeSet.has((chip.getAttribute('data-tag') || '').toLowerCase()));
    });
    const ta = getFieldEl('sf-pg-neg-output');
    if (ta) emitText(ta, state.negSelected.join(', '));
  };

  setTimeout(() => {
    renderWeights();
    syncChips();
    const allNeg = getAllNegTags();
    if (!state.negInitialized && allNeg.length > 0) {
      state.negInitialized = true;
      state.negSelected = allNeg;
      syncNegUI();
    }
  }, 300);
"""
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"
PRESETS_DIR = Path(__file__).resolve().parent / "presets"
PROMPT_TAGS_PATH = Path(__file__).resolve().parent / "prompts" / "danbooru_tags.json"
NEGATIVE_TAGS_PATH = Path(__file__).resolve().parent / "prompts" / "negative_tags.json"
WAN_TEMPLATE_PATH = WORKFLOWS_DIR / "wan22_i2v_api.json"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_negative_tags() -> dict[str, list[dict[str, str]]]:
    if not NEGATIVE_TAGS_PATH.exists():
        return {}
    try:
        raw = json.loads(NEGATIVE_TAGS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def render_negative_tags_html(catalog: dict[str, list[dict[str, str]]]) -> str:
    if not catalog:
        return "<p>No se encontraron tags en <code>prompts/negative_tags.json</code>.</p>"
    sections: list[str] = ['<div class="sf-tag-board">']
    for idx, (cat_name, items) in enumerate(catalog.items()):
        if not isinstance(items, list) or not items:
            continue
        open_attr = " open" if idx < 2 else ""
        chips: list[str] = []
        for entry in items:
            if isinstance(entry, str):
                tag, desc = entry.strip(), ""
            elif isinstance(entry, dict):
                tag = str(entry.get("tag", "")).strip()
                desc = str(entry.get("desc", "")).strip()
            else:
                continue
            if not tag:
                continue
            tag_esc = html.escape(tag, quote=True)
            help_html = (
                f'<span class="sf-tag-help" data-tip="{html.escape(desc, quote=True)}" aria-label="{html.escape(desc, quote=True)}">?</span>'
                if desc
                else ""
            )
            chips.append(
                f'<span class="sf-tag-chip sf-neg-chip active" data-tag="{tag_esc}">'
                f'<button type="button" class="sf-tag-btn sf-neg-btn" data-tag="{tag_esc}">{html.escape(tag)}</button>'
                f"{help_html}</span>"
            )
        sections.append(
            f'<details class="sf-tag-cat"{open_attr}>'
            f"<summary>{html.escape(str(cat_name))} ({len(chips)})</summary>"
            f'<div class="sf-tag-grid">{"".join(chips)}</div>'
            "</details>"
        )
    sections.append("</div>")
    return "".join(sections)


def load_prompt_tags() -> dict[str, Any]:
    if not PROMPT_TAGS_PATH.exists():
        return {}
    try:
        raw = json.loads(PROMPT_TAGS_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def count_prompt_tags(catalog: dict[str, Any]) -> tuple[int, int]:
    cat_count = 0
    tag_count = 0
    for val in catalog.values():
        if isinstance(val, dict) and isinstance(val.get("categories"), dict):
            for items in val["categories"].values():
                if isinstance(items, list):
                    cat_count += 1
                    tag_count += len(items)
        elif isinstance(val, list):
            cat_count += 1
            tag_count += len(val)
    return cat_count, tag_count


def render_prompt_tags_html(catalog: dict[str, Any]) -> str:
    if not catalog:
        return "<p>No se encontraron tags en <code>prompts/danbooru_tags.json</code>.</p>"

    block_order = ["calidad", "sujeto", "accion", "secundario", "lugar"]
    sections: list[str] = ['<div class="sf-tag-board">']

    def _render_category(block_id: str, cat_name: str, items: list[Any], open_default: bool) -> None:
        if not isinstance(items, list) or not items:
            return
        open_attr = " open" if open_default else ""
        cat_esc = html.escape(str(cat_name))
        block_esc = html.escape(str(block_id), quote=True)
        chips: list[str] = []
        for entry in items:
            if isinstance(entry, str):
                tag, desc = entry.strip(), ""
            elif isinstance(entry, dict):
                tag = str(entry.get("tag", "")).strip()
                desc = str(entry.get("desc", "")).strip()
            else:
                continue
            if not tag:
                continue
            tag_esc = html.escape(tag, quote=True)
            search_esc = html.escape(f"{tag} {desc} {cat_name} {block_id}", quote=True)
            help_html = (
                f'<span class="sf-tag-help" data-tip="{html.escape(desc, quote=True)}" aria-label="{html.escape(desc, quote=True)}">?</span>'
                if desc
                else ""
            )
            chips.append(
                f'<span class="sf-tag-chip" data-tag="{tag_esc}" data-block="{block_esc}" data-search="{search_esc}">'
                f'<button type="button" class="sf-tag-btn" data-tag="{tag_esc}" data-block="{block_esc}">{html.escape(tag)}</button>'
                f"{help_html}</span>"
            )
        sections.append(
            f'<details class="sf-tag-cat"{open_attr}>'
            f"<summary>{cat_esc} ({len(chips)})</summary>"
            f'<div class="sf-tag-grid">{"".join(chips)}</div>'
            "</details>"
        )

    is_nested = any(isinstance(v, dict) and "categories" in v for v in catalog.values())
    if is_nested:
        for b_idx, block_id in enumerate(block_order):
            block_data = catalog.get(block_id)
            if not isinstance(block_data, dict):
                continue
            title = html.escape(str(block_data.get("title", block_id.title())))
            cats = block_data.get("categories", {})
            if not isinstance(cats, dict):
                continue
            sections.append(f'<div class="sf-block-title">{b_idx + 1}. {title}</div>')
            for c_idx, (cat_name, items) in enumerate(cats.items()):
                _render_category(block_id, cat_name, items, open_default=(b_idx < 2 and c_idx < 2))
    else:
        for idx, (cat_name, items) in enumerate(catalog.items()):
            _render_category("sujeto", cat_name, items, open_default=(idx < 4))

    sections.append("</div>")
    return "".join(sections)



def load_presets() -> dict[str, dict[str, Any]]:
    presets: dict[str, dict[str, Any]] = {}
    if not PRESETS_DIR.exists():
        return presets
    for p in sorted(PRESETS_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            key = data.get("label") or data.get("name") or p.stem
            presets[key] = data
        except Exception:
            pass
    return presets


class LoopController:
    """Controla el bucle continuo (Generar / Skip / Pause / Stop) y conserva los últimos ajustes."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.skip_event = threading.Event()
        self.pause_event = threading.Event()
        self.is_running = False
        self.latest_params: dict[str, Any] = {}
        self.gallery_records: list[dict[str, Any]] = []
        self.selected_index: int | None = None
        self.uploaded_face_cache: dict[tuple[str, int, int], str] = {}

    def update_params(self, params: dict[str, Any]) -> None:
        with self.lock:
            self.latest_params = dict(params)

    def get_params(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.latest_params)

    def start(self, params: dict[str, Any]) -> None:
        with self.lock:
            self.stop_event.clear()
            self.skip_event.clear()
            self.pause_event.clear()
            self.is_running = True
            self.latest_params = dict(params)

    def stop(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()

    def skip(self) -> None:
        self.skip_event.set()

    def toggle_pause(self) -> bool:
        if self.pause_event.is_set():
            self.pause_event.clear()
            return False
        self.pause_event.set()
        return True


def _make_demo_frame(
    seed: int,
    step: int,
    total_steps: int,
    stage_label: str,
    width: int,
    height: int,
    prompt: str,
) -> Image.Image:
    """Genera una imagen de vista previa en modo simulación (sin GPU)."""
    rng = random.Random(seed)
    base_color = (rng.randint(35, 110), rng.randint(35, 110), rng.randint(55, 130))
    ratio = max(0.05, min(step / max(total_steps, 1), 1.0))
    accent = (
        int(base_color[0] + 110 * ratio),
        int(base_color[1] + 95 * ratio),
        int(base_color[2] + 120 * ratio),
    )
    img = Image.new("RGB", (min(width, 640), min(height, 640)), base_color)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    radius = int(min(w, h) * (0.15 + 0.25 * ratio))
    cx, cy = w // 2, h // 2
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=accent)
    draw.rectangle((12, h - 76, w - 12, h - 12), fill=(15, 15, 25))
    short_prompt = (prompt or "(sin prompt)")[:48]
    draw.text((22, h - 66), f"[DEMO] {stage_label} | Step {step}/{total_steps}", fill=(240, 240, 255))
    draw.text((22, h - 46), f"Seed: {seed} | {short_prompt}", fill=(195, 205, 230))
    return img


def _collect_params(
    positive: str,
    negative: str,
    main_ckpt: str,
    resolution_label: str,
    quality_label: str,
    face_image: str | None,
    face_crop_enabled: bool,
    face_crop_x: float,
    face_crop_y: float,
    face_crop_zoom: float,
    face_crop_rotate: float,
    two_stage: bool,
    stage1_ckpt: str,
    switch_step: int,
    seed: int,
    cfg: float,
    clip_skip: int,
    sampler: str,
    scheduler: str,
    instantid_w: float,
    instantid_cn_w: float,
    faceid_w: float,
    freeu_enabled: bool,
    freeu_b1: float,
    freeu_b2: float,
    freeu_s1: float,
    freeu_s2: float,
    demo_mode: bool,
    *lora_args: Any,
) -> dict[str, Any]:
    loras: list[tuple[bool, str, float]] = []
    for i in range(NUM_LORA_SLOTS):
        enabled = bool(lora_args[i])
        name = str(lora_args[NUM_LORA_SLOTS + i] or "")
        weight = float(lora_args[2 * NUM_LORA_SLOTS + i] or 0.0)
        loras.append((enabled, name, weight))

    width, height = RESOLUTION_PRESETS.get(resolution_label, (832, 1216))
    steps = QUALITY_PRESETS.get(quality_label, 30)
    return {
        "positive": positive,
        "negative": negative,
        "main_checkpoint": main_ckpt,
        "width": width,
        "height": height,
        "quality_label": quality_label,
        "steps": steps,
        "face_image": face_image,
        "face_crop_enabled": bool(face_crop_enabled),
        "face_crop_x": float(face_crop_x),
        "face_crop_y": float(face_crop_y),
        "face_crop_zoom": float(face_crop_zoom),
        "face_crop_rotate": float(face_crop_rotate),
        "two_stage": bool(two_stage),
        "stage1_checkpoint": stage1_ckpt,
        "switch_step": int(switch_step),
        "seed": int(seed) if seed is not None else -1,
        "cfg": float(cfg),
        "clip_skip": int(clip_skip),
        "sampler": sampler,
        "scheduler": scheduler,
        "instantid_weight": float(instantid_w),
        "instantid_cn_weight": float(instantid_cn_w),
        "faceid_weight": float(faceid_w),
        "freeu_enabled": bool(freeu_enabled),
        "freeu_b1": float(freeu_b1),
        "freeu_b2": float(freeu_b2),
        "freeu_s1": float(freeu_s1),
        "freeu_s2": float(freeu_s2),
        "demo_mode": bool(demo_mode),
        "loras": loras,
    }


def _save_output_image(img: Image.Image, seed: int) -> str:
    path = OUTPUTS_DIR / f"rv_{int(time.time() * 1000)}_{seed}.png"
    img.save(path)
    return str(path)


def crop_face_to_square(
    image_path: str,
    x_pct: float = 50.0,
    y_pct: float = 25.0,
    zoom: float = 1.0,
    rotate_deg: float = 0.0,
    out_size: int = 1024,
) -> str:
    """Recorta una foto de rostro a cuadrado 1:1 con rotación (°), encuadre (X%, Y%) y zoom ajustables."""
    p = Path(image_path)
    if not p.exists():
        return image_path
    with Image.open(p) as im:
        im = im.convert("RGB")
        deg = float(rotate_deg)
        if abs(deg) > 0.01:
            im = im.rotate(-deg, resample=Image.BICUBIC, expand=True, fillcolor=(0, 0, 0))
        w, h = im.size
        base_side = min(w, h)
        z = max(1.0, min(float(zoom), 3.0))
        side = max(16, int(round(base_side / z)))
        max_x = max(0, w - side)
        max_y = max(0, h - side)
        left = int(round(max_x * max(0.0, min(float(x_pct) / 100.0, 1.0))))
        top = int(round(max_y * max(0.0, min(float(y_pct) / 100.0, 1.0))))
        cropped = im.crop((left, top, left + side, top + side))
        if cropped.size[0] != out_size:
            cropped = cropped.resize((out_size, out_size), Image.LANCZOS)
        crop_dir = Path(tempfile.gettempdir()) / "rv_face_crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        key = (
            f"{p.stem}_{p.stat().st_size}_{int(p.stat().st_mtime)}_"
            f"{int(x_pct)}_{int(y_pct)}_{int(round(z * 100))}_{int(round(deg))}.png"
        )
        out_path = crop_dir / key
        if not out_path.exists():
            cropped.save(out_path, format="PNG")
        return str(out_path)


def extract_face_images(inputs: Any) -> list[str]:
    """Convierte 1 foto, varias fotos sueltas o un .zip de faceset en una lista de rutas de imagen."""
    if not inputs:
        return []
    if isinstance(inputs, (str, Path)):
        raw_list = [str(inputs)]
    else:
        raw_list = [
            x["name"] if isinstance(x, dict) and "name" in x else getattr(x, "name", str(x))
            for x in inputs
            if x
        ]

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    result: list[str] = []
    for item in raw_list:
        p = Path(item)
        if not p.exists():
            continue
        if p.suffix.lower() == ".zip" and zipfile.is_zipfile(p):
            extract_dir = Path(tempfile.mkdtemp(prefix="rv_faceset_"))
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(extract_dir)
            for inner in sorted(extract_dir.rglob("*")):
                if inner.is_file() and inner.suffix.lower() in exts and "__MACOSX" not in str(inner):
                    result.append(str(inner))
        elif p.suffix.lower() in exts:
            result.append(str(p))
    return result


def scan_output_images(*dirs: str | Path) -> list[tuple[str, str]]:
    """Lista todas las imágenes guardadas en outputs/ (más antiguas primero)."""
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    found: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        folder = Path(d)
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
    found.sort(key=lambda p: p.stat().st_mtime, reverse=False)
    return [(str(p), p.name) for p in found]


def scan_output_videos(*dirs: str | Path) -> list[str]:
    """Lista videos .mp4/.webm/.mov guardados en outputs/ (en orden de creación)."""
    exts = {".mp4", ".webm", ".mov"}
    found: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        folder = Path(d)
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
    found.sort(key=lambda p: p.stat().st_mtime, reverse=False)
    return [str(p) for p in found]


def extract_last_frame(video_path: str) -> tuple[str | None, str]:
    """Extrae el último frame de un video usando ffmpeg."""
    if not video_path or not Path(video_path).exists():
        return None, "Primero genera o carga un video."
    if not shutil.which("ffmpeg"):
        return None, "ffmpeg no está instalado en este equipo (en Colab ya viene incluido)."
    out_path = OUTPUTS_DIR / f"lastframe_{int(time.time() * 1000)}.png"
    cmd = [
        "ffmpeg", "-y", "-sseof", "-0.5", "-i", str(video_path),
        "-update", "1", "-q:v", "2", str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_path.exists():
        return None, f"Error extrayendo último frame: {res.stderr[-250:]}"
    return str(out_path), f"📸 Último frame cargado en Imagen de entrada ({out_path.name})."


def _probe_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def _probe_video_size(video_path: str) -> tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(video_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        w, h = res.stdout.strip().split("x")
        return int(w), int(h)
    except Exception:
        return 480, 704


def get_video_thumbnail(video_path: str) -> str:
    """Genera/cachea una miniatura PNG de un video con ffmpeg para mostrarla en la galería."""
    p = Path(video_path)
    if not p.exists() or not shutil.which("ffmpeg"):
        return ""
    thumb_dir = Path(tempfile.gettempdir()) / "rv_vid_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    key = f"{p.stem}_{p.stat().st_size}_{int(p.stat().st_mtime)}.jpg"
    out_path = thumb_dir / key
    if out_path.exists():
        return str(out_path)
    cmd = [
        "ffmpeg", "-y", "-i", str(p),
        "-vframes", "1", "-q:v", "4", "-vf", "scale=320:-2", str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode == 0 and out_path.exists():
        return str(out_path)
    return ""


def build_video_gallery(video_paths: list[str], numbered: bool = False) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for idx, vp in enumerate(video_paths, start=1):
        thumb = get_video_thumbnail(vp)
        name = Path(vp).name
        label = f"#{idx} {name}" if numbered else name
        if thumb:
            items.append((thumb, label))
    return items


def stitch_videos(
    video_paths: list[str],
    trim_frames: int = 1,
    crossfade_sec: float = 0.0,
) -> tuple[str | None, str]:
    """Une varios videos en secuencia con recorte opcional de frames iniciales y crossfade."""
    paths = [str(p) for p in video_paths if p and Path(p).exists()]
    if len(paths) < 2:
        return None, "Selecciona o sube al menos 2 videos para unir."
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return None, "ffmpeg/ffprobe no están instalados (en Colab ya vienen incluidos)."

    target_w, target_h = _probe_video_size(paths[0])
    out_path = OUTPUTS_DIR / f"rv_joined_{int(time.time() * 1000)}.mp4"

    inputs: list[str] = []
    for p in paths:
        inputs.extend(["-i", p])

    trim_n = max(0, int(trim_frames))
    fade = max(0.0, float(crossfade_sec))
    filter_parts: list[str] = []
    durations: list[float] = []

    for idx, p in enumerate(paths):
        d = _probe_video_duration(p)
        chain = f"[{idx}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        if idx > 0 and trim_n > 0:
            chain += f",trim=start_frame={trim_n},setpts=PTS-STARTPTS"
            # Aproximación conservadora para offset de crossfade (asume ~16 fps si no se conoce exacto)
            d = max(0.1, d - (trim_n / 16.0))
        else:
            chain += ",setpts=PTS-STARTPTS"
        filter_parts.append(f"{chain}[v{idx}]")
        durations.append(d)

    if fade > 0.01:
        prev = "v0"
        offset = max(0.0, durations[0] - fade)
        for idx in range(1, len(paths)):
            out_lbl = f"xf{idx}" if idx < len(paths) - 1 else "vout"
            filter_parts.append(
                f"[{prev}][v{idx}]xfade=transition=fade:duration={fade:.3f}:offset={offset:.3f}[{out_lbl}]"
            )
            prev = out_lbl
            offset = max(0.0, offset + durations[idx] - fade)
    else:
        concat_in = "".join(f"[v{idx}]" for idx in range(len(paths)))
        filter_parts.append(f"{concat_in}concat=n={len(paths)}:v=1:a=0[vout]")

    cmd = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
        "-movflags", "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0 or not out_path.exists():
        return None, f"❌ Error uniendo videos: {res.stderr[-300:]}"
    return str(out_path), f"✅ {len(paths)} videos unidos en {out_path.name} (trim={trim_n}f, crossfade={fade:.2f}s)."


def load_output_records(folder: Path) -> list[dict[str, Any]]:
    """Carga registros de galería desde outputs/ (incluye seed si viene en el nombre rv_*_<seed>.png)."""
    records: list[dict[str, Any]] = []
    for path_str, name in scan_output_images(folder):
        seed_val: int | None = None
        stem = Path(name).stem
        parts = stem.split("_")
        if len(parts) >= 3 and parts[0] == "rv" and parts[-1].isdigit():
            seed_val = int(parts[-1])
        records.append(
            {
                "path": path_str,
                "seed": seed_val if seed_val is not None else -1,
                "steps": "?",
                "params": None,
            }
        )
    return records


def _format_gallery(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for r in records:
        if r.get("seed", -1) != -1 and r.get("steps") != "?":
            label = f"Seed {r['seed']} | {r['steps']}st"
        elif r.get("seed", -1) != -1:
            label = f"Seed {r['seed']}"
        else:
            label = Path(r["path"]).name
        items.append((r["path"], label))
    return items


def build_ui(
    comfy_url: str = "http://127.0.0.1:8188",
    comfy_dir: str | Path = "./ComfyUI",
    comfy_port: int = 8188,
    vram_mode: str = "auto",
    initial_cache_none: bool = False,
    comfy_proc: subprocess.Popen | None = None,
) -> gr.Blocks:
    client = ComfyClient(base_url=comfy_url, comfy_dir=comfy_dir)
    controller = LoopController()
    controller.gallery_records = load_output_records(OUTPUTS_DIR)
    proc_state: dict[str, Any] = {
        "proc": comfy_proc,
        "cache_none": bool(initial_cache_none),
    }

    def get_status_banner() -> str:
        mode_tag = "🛡️ `--cache-none`" if proc_state["cache_none"] else "⚡ `caché activa`"
        if client.is_alive():
            return f"🟢 **ComfyUI conectado:** `{client.base_url}` ({mode_tag})"
        return (
            f"🟡 **ComfyUI no detectado en** `{client.base_url}` — "
            "puedes probar toda la interfaz activando **Modo simulación (sin GPU)**."
        )

    def get_model_choices() -> tuple[list[str], list[str]]:
        ckpts = client.list_checkpoints() or ["(Ninguno detectado)"]
        loras = ["(Ninguno)"] + client.list_loras()
        return ckpts, loras

    init_ckpts, init_loras = get_model_choices()
    init_alive = client.is_alive()
    presets = load_presets()
    preset_labels = list(presets.keys())
    default_preset_label = next(
        (lbl for lbl, data in presets.items() if data.get("name", "").lower() == "realistic"),
        preset_labels[0] if preset_labels else None,
    )
    default_preset = presets.get(default_preset_label, {}) if default_preset_label else {}
    default_ckpt = default_preset.get("default_model", init_ckpts[0])
    if default_ckpt not in init_ckpts:
        init_ckpts = [default_ckpt] + init_ckpts
    default_lora_list = default_preset.get("default_loras", [])
    for dl in default_lora_list:
        lname = dl.get("name", "")
        if lname and lname not in init_loras:
            init_loras.append(lname)

    with gr.Blocks(title="RinneVerse") as demo:
        gr.Markdown("# 🌀 RinneVerse\nEstudio creativo unificado — **T2I (SDXL)** → **I2V (Wan 2.2)** → **Descargador CivitAI**")
        with gr.Row():
            status_md = gr.Markdown(get_status_banner())
            cache_none_chk = gr.Checkbox(
                label="🛡️ --cache-none (ahorro RAM para Wan 2.2)",
                value=bool(initial_cache_none),
                scale=1,
            )
            restart_comfy_btn = gr.Button("🔄 Aplicar y reiniciar ComfyUI", scale=1)

        with gr.Tabs(selected="tab_t2i") as main_tabs:
            # ================================================================
            # PESTAÑA 1: T2I (SDXL)
            # ================================================================
            with gr.Tab("🖼️ T2I (SDXL)", id="tab_t2i"):
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Row():
                            preset_dd = gr.Dropdown(
                                label="Preset rápido",
                                choices=preset_labels,
                                value=default_preset_label,
                                scale=3,
                            )
                            download_preset_btn = gr.Button(
                                "📥 Descargar preset",
                                scale=2,
                            )

                        positive_in = gr.Textbox(
                            label="Prompt positivo",
                            value=default_preset.get("default_prompt", ""),
                            placeholder="Ej: a person writing at a wooden desk, looking down at a notebook, cinematic lighting...",
                            lines=3,
                        )
                        negative_in = gr.Textbox(
                            label="Prompt negativo",
                            value=default_preset.get(
                                "default_prompt_negative",
                                "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, deformed",
                            ),
                            lines=2,
                        )

                        with gr.Row():
                            main_ckpt_dd = gr.Dropdown(
                                label="Checkpoint SDXL (Principal / Etapa 2)",
                                choices=init_ckpts,
                                value=default_ckpt,
                                allow_custom_value=True,
                                scale=4,
                            )
                            refresh_models_btn = gr.Button("🔄", scale=1, min_width=44)

                        with gr.Row():
                            resolution_dd = gr.Dropdown(
                                label="Resolución",
                                choices=list(RESOLUTION_PRESETS.keys()),
                                value=default_preset.get(
                                    "default_resolution",
                                    "2:3 — 832 × 1216 (Vertical SDXL)",
                                ),
                            )
                            quality_radio = gr.Radio(
                                label="Calidad (Steps)",
                                choices=list(QUALITY_PRESETS.keys()),
                                value=default_preset.get("default_quality", "Speed (30 steps)"),
                            )

                        face_image_in = gr.File(
                            label="Foto(s) de rostro o faceset .zip (opcional — InstantID + FaceID Plus v2)",
                            file_count="multiple",
                            file_types=["image", ".zip"],
                        )
                        with gr.Accordion("✂️ Ajustar recorte cuadrado (1:1) del rostro", open=False):
                            face_crop_enabled_chk = gr.Checkbox(
                                label="Recortar a cuadrado 1:1 antes de enviar a InstantID / FaceID",
                                value=True,
                            )
                            face_crop_preview = gr.Image(
                                label="Vista previa del recorte cuadrado",
                                type="filepath",
                                height=220,
                                interactive=False,
                            )
                            with gr.Row():
                                face_crop_x_sl = gr.Slider(
                                    label="Posición X (%)",
                                    minimum=0,
                                    maximum=100,
                                    step=1,
                                    value=50,
                                )
                                face_crop_y_sl = gr.Slider(
                                    label="Posición Y (%)",
                                    minimum=0,
                                    maximum=100,
                                    step=1,
                                    value=25,
                                )
                                face_crop_zoom_sl = gr.Slider(
                                    label="Zoom",
                                    minimum=1.0,
                                    maximum=3.0,
                                    step=0.05,
                                    value=1.0,
                                )
                            face_crop_rotate_sl = gr.Slider(
                                label="Rotación (°)",
                                minimum=-180,
                                maximum=180,
                                step=1,
                                value=0,
                            )

                        demo_mode_chk = gr.Checkbox(
                            label="Modo simulación (sin GPU, para probar la UI en local)",
                            value=not init_alive,
                        )

                        with gr.Accordion("⚙️ Avanzado (2 etapas, LoRAs, Seed, Identidad)", open=False):
                            gr.Markdown("### 🔀 Generación en 2 etapas (Pose/Concepto → Realista)")
                            two_stage_chk = gr.Checkbox(
                                label="Activar modo 2 etapas (ej. Illustrious → SDXL Realista)",
                                value=False,
                            )
                            stage1_ckpt_dd = gr.Dropdown(
                                label="Checkpoint Etapa 1 (Concepto / Pose)",
                                choices=init_ckpts,
                                value=init_ckpts[0],
                                allow_custom_value=True,
                            )
                            default_quality_label = default_preset.get("default_quality", "Faster (17 steps)")
                            default_steps_total = QUALITY_PRESETS.get(default_quality_label, 17)
                            switch_step_sl = gr.Slider(
                                label="Paso de cambio (Etapa 1 → Etapa 2)",
                                minimum=1,
                                maximum=max(1, default_steps_total - 1),
                                step=1,
                                value=min(int(default_preset.get("default_switch_step", 6)), max(1, default_steps_total - 1)),
                            )

                            gr.Markdown("### 🎨 Sampler & Seed")
                            with gr.Row():
                                seed_in = gr.Number(
                                    label="Seed (-1 = aleatoria)",
                                    value=-1,
                                    precision=0,
                                )
                                cfg_sl = gr.Slider(
                                    label="CFG",
                                    minimum=1.0,
                                    maximum=15.0,
                                    step=0.5,
                                    value=float(default_preset.get("default_cfg_scale", 6.0)),
                                )
                                clip_skip_sl = gr.Radio(
                                    label="CLIP Skip",
                                    choices=[1, 2],
                                    value=int(default_preset.get("default_clip_skip", 1)),
                                )
                            with gr.Row():
                                sampler_dd = gr.Dropdown(
                                    label="Sampler",
                                    choices=SAMPLERS,
                                    value=default_preset.get("default_sampler", "dpmpp_2m"),
                                )
                                scheduler_dd = gr.Dropdown(
                                    label="Scheduler",
                                    choices=SCHEDULERS,
                                    value=default_preset.get("default_scheduler", "karras"),
                                )

                            gr.Markdown("### 👤 Pesos de Identidad (solo si subes foto de rostro)")
                            instantid_w_sl = gr.Slider(
                                label="Peso InstantID",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=0.75,
                            )
                            instantid_cn_sl = gr.Slider(
                                label="Peso ControlNet InstantID (bajo = el prompt gira la cabeza libremente)",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=0.35,
                            )
                            faceid_w_sl = gr.Slider(
                                label="Peso FaceID Plus v2",
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=0.60,
                            )
                            dl_identity_btn = gr.Button("📥 Descargar modelos de Identidad (InstantID + FaceID)")
                            identity_dl_status = gr.Textbox(
                                label="Estado modelos de Identidad",
                                value="Solo necesario la primera vez que uses foto(s) de rostro.",
                                interactive=False,
                            )

                            gr.Markdown(
                                '### ✨ FreeU_V2 '
                                '<span title="FreeU_V2 ajusta cómo la U-Net balancea estructura y detalle fino en cada paso (sin usar VRAM extra). '
                                'Valores suaves como 1.01 / 1.02 / 0.99 / 0.95 dan un toque extra de nitidez sin quemar la piel." '
                                'style="display:inline-block;width:18px;height:18px;line-height:18px;text-align:center;'
                                'border-radius:50%;background:#3b82f6;color:#fff;font-size:12px;font-weight:bold;cursor:help;">?</span>'
                            )
                            freeu_enabled_chk = gr.Checkbox(
                                label="Activar FreeU_V2",
                                value=False,
                            )
                            with gr.Row():
                                freeu_b1_sl = gr.Slider(label="B1", minimum=0.0, maximum=2.0, step=0.01, value=1.01)
                                freeu_b2_sl = gr.Slider(label="B2", minimum=0.0, maximum=2.0, step=0.01, value=1.02)
                            with gr.Row():
                                freeu_s1_sl = gr.Slider(label="S1", minimum=0.0, maximum=2.0, step=0.01, value=0.99)
                                freeu_s2_sl = gr.Slider(label="S2", minimum=0.0, maximum=2.0, step=0.01, value=0.95)

                            gr.Markdown("### 🧩 LoRAs (5 slots, peso -10.0 a 10.0)")
                            lora_checks: list[gr.Checkbox] = []
                            lora_dropdowns: list[gr.Dropdown] = []
                            lora_weights: list[gr.Slider] = []
                            for idx in range(NUM_LORA_SLOTS):
                                preset_lora = (
                                    default_lora_list[idx] if idx < len(default_lora_list) else {}
                                )
                                with gr.Row():
                                    chk = gr.Checkbox(
                                        label=f"LoRA {idx + 1}",
                                        value=bool(preset_lora.get("enabled", False)),
                                        scale=1,
                                        min_width=80,
                                    )
                                    dd = gr.Dropdown(
                                        label=f"Archivo {idx + 1}",
                                        choices=init_loras,
                                        value=preset_lora.get("name", "(Ninguno)"),
                                        allow_custom_value=True,
                                        scale=4,
                                    )
                                    wt = gr.Slider(
                                        label="Peso",
                                        minimum=-10.0,
                                        maximum=10.0,
                                        step=0.05,
                                        value=float(preset_lora.get("weight", 0.8)),
                                        scale=2,
                                    )
                                    lora_checks.append(chk)
                                    lora_dropdowns.append(dd)
                                    lora_weights.append(wt)

                    with gr.Column(scale=5):
                        with gr.Row():
                            gen_btn = gr.Button("▶️ Generar (Continuo)", variant="primary", visible=True)
                            stop_btn = gr.Button("⏹️ Stop", variant="stop", visible=False)
                            skip_btn = gr.Button("⏭️ Skip", visible=False)
                            pause_btn = gr.Button("⏸️ Pause", visible=False)

                        t2i_status = gr.Textbox(
                            label="Estado / Step en vivo",
                            value="Listo. Presiona ▶️ Generar para iniciar el bucle continuo.",
                            interactive=False,
                        )
                        preview_img = gr.Image(
                            label="Preview en vivo",
                            type="pil",
                            height=360,
                            interactive=False,
                        )
                        gallery = gr.Gallery(
                            label="Galería de imágenes generadas",
                            value=_format_gallery(controller.gallery_records),
                            columns=3,
                            height=320,
                            object_fit="contain",
                            allow_preview=True,
                        )
                        with gr.Row():
                            use_seed_btn = gr.Button("📌 Usar esta Seed")
                            load_settings_btn = gr.Button("🔁 Cargar ajustes")
                            send_i2v_btn = gr.Button("➡️ Enviar a I2V", variant="primary")
                        selected_info = gr.Textbox(
                            label="Imagen seleccionada",
                            value="Haz clic en una imagen de la galería para seleccionarla.",
                            interactive=False,
                        )

            # ================================================================
            # PESTAÑA: PROMPT GENERATOR (DANBOORU TAGS)
            # ================================================================
            with gr.Tab("✨ Prompt Generator", id="tab_prompt_gen"):
                gr.Markdown(
                    "Los tags se ordenan **automáticamente** en 6 bloques: "
                    "**Calidad → Sujeto y rasgos → Acción/Pose → Personaje 2 → Lugar/Luz → Extras**. "
                    "Cada bloque tiene su propio **`Custom`** independiente (cambiar uno no toca los demás). "
                    "Pasa el mouse sobre **`?`** para ver descripciones."
                )
                with gr.Row():
                    with gr.Column(scale=7):
                        with gr.Row():
                            pg_search = gr.Textbox(
                                label="Buscar tag o descripción",
                                placeholder="Ej: tsurime, kimono, ojos, luz...",
                                elem_id="sf-pg-search",
                                interactive=True,
                                scale=4,
                            )
                            pg_reload_btn = gr.Button("🔄 Recargar JSON", scale=1)
                        pg_board = gr.HTML(value=render_prompt_tags_html(load_prompt_tags()))
                    with gr.Column(scale=5):
                        pg_output = gr.Textbox(
                            label="Prompt positivo armado (orden automático)",
                            placeholder="Aquí se construye tu prompt...",
                            lines=4,
                            interactive=True,
                            elem_id="sf-pg-output",
                        )
                        with gr.Row():
                            pg_send_btn = gr.Button("📤 Enviar a T2I (SDXL)", variant="primary")
                            pg_append_btn = gr.Button("➕ Agregar a T2I")
                        with gr.Row():
                            pg_clear_tags_btn = gr.Button("🧹 Limpiar tags")
                            pg_clear_all_btn = gr.Button("🗑️ Limpiar todo")
                        pg_status = gr.Markdown("")
                        gr.Markdown("**Tags seleccionados (pesos `-` / `+` / `×`)**")
                        pg_weights_html = gr.HTML(
                            value='<div id="sf-pg-weights" class="sf-weight-list"><div class="sf-weight-empty">Selecciona tags para ajustar su peso (ej. 1.2) o quitarlos.</div></div>'
                        )
                        pg_custom_calidad = gr.Textbox(
                            label="1. Calidad y Estilo — Custom",
                            placeholder="Opcional: tags extra de calidad o estilo...",
                            lines=1,
                            interactive=True,
                            elem_id="sf-pg-custom-calidad",
                        )
                        pg_custom_sujeto = gr.Textbox(
                            label="2. Sujeto / Personaje principal y rasgos — Custom (texto libre)",
                            placeholder="Ej: 1girl, long dark wavy hair, warm amber eyes, subtle smile...",
                            lines=2,
                            interactive=True,
                            elem_id="sf-pg-custom-sujeto",
                        )
                        pg_custom_accion = gr.Textbox(
                            label="3. Acción / Pose y encuadre — Custom",
                            placeholder="Opcional: pose o ángulo personalizado...",
                            lines=1,
                            interactive=True,
                            elem_id="sf-pg-custom-accion",
                        )
                        with gr.Row():
                            pg_custom_secundario = gr.Textbox(
                                label="4. Personaje secundario — Custom (texto libre)",
                                placeholder="Opcional: describe al 2º personaje...",
                                lines=1,
                                interactive=True,
                                elem_id="sf-pg-custom-secundario",
                                scale=3,
                            )
                            pg_break_chk = gr.Checkbox(
                                label="BREAK",
                                value=False,
                                interactive=True,
                                elem_id="sf-pg-break",
                                scale=1,
                            )
                        pg_custom_lugar = gr.Textbox(
                            label="5. Lugar e iluminación — Custom",
                            placeholder="Opcional: detalles del fondo o luz...",
                            lines=1,
                            interactive=True,
                            elem_id="sf-pg-custom-lugar",
                        )
                        pg_custom_extras = gr.Textbox(
                            label="6. Extras / Énfasis (al final) — Custom",
                            placeholder="Opcional: tags finales o repetidos para reforzar...",
                            lines=1,
                            interactive=True,
                            elem_id="sf-pg-custom-extras",
                        )

                gr.Markdown("### 🚫 Tags Negativos (todos activos de entrada — haz clic para quitar)")
                with gr.Row():
                    with gr.Column(scale=7):
                        pg_neg_reload_btn = gr.Button("🔄 Recargar negativos JSON", size="sm")
                        pg_neg_board = gr.HTML(value=render_negative_tags_html(load_negative_tags()))
                    with gr.Column(scale=5):
                        pg_neg_output = gr.Textbox(
                            label="Prompt negativo armado",
                            value=", ".join(
                                (e.get("tag", "") if isinstance(e, dict) else str(e)).strip()
                                for items in load_negative_tags().values()
                                if isinstance(items, list)
                                for e in items
                                if (e.get("tag", "") if isinstance(e, dict) else str(e)).strip()
                            ),
                            placeholder="Haz clic en los tags de la izquierda...",
                            lines=4,
                            interactive=True,
                            elem_id="sf-pg-neg-output",
                        )
                        with gr.Row():
                            pg_neg_send_btn = gr.Button("📤 Enviar a Negativo (T2I)", variant="primary")
                            pg_neg_append_btn = gr.Button("➕ Agregar a Negativo (T2I)")
                        pg_neg_clear_btn = gr.Button("🧹 Limpiar negativos")
                        pg_neg_status = gr.Markdown("")


            # ================================================================
            # PESTAÑA 2: I2V (WAN 2.2)
            # ================================================================
            with gr.Tab("🎬 I2V (Wan 2.2)", id="tab_i2v"):
                with gr.Row():
                    with gr.Column(scale=5):
                        i2v_image_in = gr.Image(
                            label="Imagen de entrada (puedes enviarla desde T2I)",
                            type="filepath",
                            height=300,
                        )
                        i2v_positive = gr.Textbox(
                            label="Prompt positivo (movimiento y escena)",
                            value="A woman walking towards the viewer",
                            lines=3,
                        )
                        i2v_negative = gr.Textbox(
                            label="Prompt negativo",
                            value="worst quality, low quality, static, blurry, deformed, ugly, extra fingers",
                            lines=2,
                        )
                        with gr.Row():
                            i2v_width = gr.Number(label="Width", value=480, precision=0)
                            i2v_height = gr.Number(label="Height", value=704, precision=0)
                            i2v_length = gr.Number(label="Frames (33≈2s, 81≈5s)", value=33, precision=0)
                            i2v_fps = gr.Number(label="FPS", value=16, precision=0)
                        with gr.Row():
                            i2v_steps = gr.Number(label="Steps", value=6, precision=0)
                            i2v_cfg = gr.Number(label="CFG", value=1.0)
                            i2v_shift = gr.Number(label="Shift", value=5.0)
                            i2v_seed = gr.Number(label="Seed (-1 = aleatoria)", value=-1, precision=0)
                    with gr.Column(scale=5):
                        i2v_free_vram = gr.Checkbox(
                            label="Liberar VRAM de SDXL antes de generar (recomendado en Colab T4)",
                            value=True,
                        )
                        with gr.Row():
                            i2v_dl_btn = gr.Button("📥 Descargar modelos Wan 2.2 (5 archivos)")
                            i2v_gen_btn = gr.Button("🎬 Generar Video", variant="primary", visible=True)
                            i2v_stop_btn = gr.Button("⏹️ Stop Video", variant="stop", visible=False)
                        i2v_status = gr.Textbox(
                            label="Estado I2V",
                            value="Listo — usa Wan 2.2 Remix v3 GGUF (High/Low). Envía una imagen desde T2I o Galería.",
                            interactive=False,
                            lines=2,
                        )
                        i2v_video_out = gr.Video(label="Video generado")
                        i2v_last_frame_btn = gr.Button("📸 Usar último frame como nueva entrada")

            # ================================================================
            # PESTAÑA: UNIR VIDEOS (CONTINUACIONES)
            # ================================================================
            with gr.Tab("🎞️ Unir Videos", id="tab_merge") as merge_tab:
                gr.Markdown(
                    "Une varios clips `.mp4` en un solo video continuo con **ffmpeg** (sin usar GPU). "
                    "Haz clic en cualquier miniatura de **`outputs/`** o arrastra videos **uno por uno** (la caja se limpia sola para el siguiente)."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        merge_refresh_btn = gr.Button("🔄 Actualizar videos de outputs/")
                        merge_outputs_gal = gr.Gallery(
                            label="Videos disponibles en outputs/ (clic para agregar a la cola)",
                            value=build_video_gallery(scan_output_videos(OUTPUTS_DIR)),
                            columns=3,
                            height=240,
                            object_fit="contain",
                            allow_preview=False,
                        )
                        merge_upload = gr.File(
                            label="Arrastra o sube videos .mp4 aquí (uno por uno o varios — se agregan a la cola)",
                            file_count="multiple",
                            file_types=["video"],
                        )
                        merge_queue_gal = gr.Gallery(
                            label="Cola para unir (en orden #1 → #2 → ...)",
                            columns=4,
                            height=180,
                            object_fit="contain",
                            allow_preview=False,
                        )
                        with gr.Row():
                            merge_undo_btn = gr.Button("↩️ Quitar último")
                            merge_clear_btn = gr.Button("🗑️ Limpiar cola")
                        with gr.Row():
                            merge_trim_sl = gr.Slider(
                                label="Recortar inicio del clip siguiente (frames)",
                                minimum=0,
                                maximum=12,
                                step=1,
                                value=1,
                            )
                            merge_fade_sl = gr.Slider(
                                label="Crossfade (segundos, 0 = corte limpio)",
                                minimum=0.0,
                                maximum=1.0,
                                step=0.05,
                                value=0.0,
                            )
                        merge_btn = gr.Button("🔗 Unir cola en 1 video", variant="primary")
                        merge_status = gr.Textbox(label="Estado", interactive=False, lines=2)
                    with gr.Column(scale=5):
                        merge_video_out = gr.Video(label="Video unido / Vista previa")

            # ================================================================
            # PESTAÑA 3: GALERÍA DEDICADA (OUTPUT)
            # ================================================================
            with gr.Tab("🗂️ Galería", id="tab_gallery") as gal_tab:
                gr.Markdown("Todas las imágenes guardadas en `outputs/` (en orden de creación).")
                with gr.Row():
                    gal_refresh_btn = gr.Button("🔄 Actualizar galería")
                    gal_send_i2v_btn = gr.Button("➡️ Enviar seleccionada a I2V", variant="primary")
                gal_selected_info = gr.Textbox(
                    label="Archivo seleccionado",
                    value="Haz clic en una imagen para seleccionarla.",
                    interactive=False,
                )
                gal_full = gr.Gallery(
                    label="Output completo",
                    value=scan_output_images(OUTPUTS_DIR),
                    columns=4,
                    height=600,
                    object_fit="contain",
                    allow_preview=True,
                )

            # ================================================================
            # PESTAÑA 4: DESCARGADOR CIVITAI
            # ================================================================
            with gr.Tab("📥 Descargador CivitAI", id="tab_dl"):
                gr.Markdown(
                    "Descarga checkpoints o LoRAs directamente desde **CivitAI** hacia **ComfyUI/models** "
                    "sin detener el servidor ni cerrar la interfaz."
                )
                gr.Markdown("**Descargas rápidas recomendadas (SFW, directo de CivitAI):**")
                with gr.Row():
                    quick_jugg_btn = gr.Button("📸 Juggernaut XL v9 (348913)")
                    quick_realvis_btn = gr.Button("📷 RealVisXL V5.0 (789646)")
                    quick_illus_btn = gr.Button("🎨 Illustrious XL v2.0 (1684946)")
                dl_model_id = gr.Textbox(label="ID de versión de modelo en CivitAI", placeholder="Ej: 992513")
                dl_type = gr.Radio(
                    label="Tipo",
                    choices=["Checkpoint", "Lora"],
                    value="Lora",
                )
                dl_token = gr.Textbox(
                    label="CIVITAI_TOKEN (opcional si ya está en Secretos de Colab o variable de entorno)",
                    type="password",
                    placeholder="Se detecta automáticamente en Colab...",
                )
                dl_btn = gr.Button("📥 Descargar", variant="primary")
                dl_status = gr.Textbox(label="Progreso / Resultado", interactive=False, lines=3)

        # ====================================================================
        # EVENTOS Y LÓGICA
        # ====================================================================
        t2i_param_inputs = [
            positive_in,
            negative_in,
            main_ckpt_dd,
            resolution_dd,
            quality_radio,
            face_image_in,
            face_crop_enabled_chk,
            face_crop_x_sl,
            face_crop_y_sl,
            face_crop_zoom_sl,
            face_crop_rotate_sl,
            two_stage_chk,
            stage1_ckpt_dd,
            switch_step_sl,
            seed_in,
            cfg_sl,
            clip_skip_sl,
            sampler_dd,
            scheduler_dd,
            instantid_w_sl,
            instantid_cn_sl,
            faceid_w_sl,
            freeu_enabled_chk,
            freeu_b1_sl,
            freeu_b2_sl,
            freeu_s1_sl,
            freeu_s2_sl,
            demo_mode_chk,
            *lora_checks,
            *lora_dropdowns,
            *lora_weights,
        ]

        def sync_live_params(*args: Any) -> None:
            controller.update_params(_collect_params(*args))

        for comp in t2i_param_inputs:
            if hasattr(comp, "change"):
                comp.change(fn=sync_live_params, inputs=t2i_param_inputs, outputs=[])

        def update_face_crop_preview(
            files: Any,
            enabled: bool,
            x_pct: float,
            y_pct: float,
            zoom: float,
            rotate_deg: float,
        ) -> str | None:
            paths = extract_face_images(files)
            if not paths:
                return None
            if not enabled:
                return paths[0]
            return crop_face_to_square(
                paths[0], x_pct=x_pct, y_pct=y_pct, zoom=zoom, rotate_deg=rotate_deg
            )

        for fc_comp in (
            face_image_in,
            face_crop_enabled_chk,
            face_crop_x_sl,
            face_crop_y_sl,
            face_crop_zoom_sl,
            face_crop_rotate_sl,
        ):
            fc_comp.change(
                fn=update_face_crop_preview,
                inputs=[
                    face_image_in,
                    face_crop_enabled_chk,
                    face_crop_x_sl,
                    face_crop_y_sl,
                    face_crop_zoom_sl,
                    face_crop_rotate_sl,
                ],
                outputs=[face_crop_preview],
            )

        def on_quality_change(quality_label: str, current_switch: int) -> Any:
            total = QUALITY_PRESETS.get(quality_label, 30)
            new_max = max(1, total - 1)
            new_val = min(int(current_switch), new_max)
            return gr.update(maximum=new_max, value=new_val)

        quality_radio.change(
            fn=on_quality_change,
            inputs=[quality_radio, switch_step_sl],
            outputs=[switch_step_sl],
        )

        def refresh_all_models() -> tuple[Any, ...]:
            ckpts, loras = get_model_choices()
            banner = get_status_banner()
            lora_updates = [gr.update(choices=loras) for _ in range(NUM_LORA_SLOTS)]
            return (
                banner,
                gr.update(choices=ckpts, value=ckpts[0]),
                gr.update(choices=ckpts, value=ckpts[0]),
                *lora_updates,
            )

        refresh_outputs = [status_md, main_ckpt_dd, stage1_ckpt_dd, *lora_dropdowns]
        refresh_models_btn.click(fn=refresh_all_models, inputs=[], outputs=refresh_outputs)

        def apply_preset(preset_label: str) -> tuple[Any, ...]:
            p = presets.get(preset_label, {})
            if not p:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *[gr.update() for _ in range(NUM_LORA_SLOTS * 3)],
                    "Preset no encontrado.",
                )
            p_loras = p.get("default_loras", [])
            chk_updates = []
            dd_updates = []
            wt_updates = []
            for i in range(NUM_LORA_SLOTS):
                if i < len(p_loras):
                    chk_updates.append(gr.update(value=bool(p_loras[i].get("enabled", False))))
                    dd_updates.append(gr.update(value=p_loras[i].get("name", "(Ninguno)")))
                    wt_updates.append(gr.update(value=float(p_loras[i].get("weight", 0.8))))
                else:
                    chk_updates.append(gr.update(value=False))
                    dd_updates.append(gr.update(value="(Ninguno)"))
                    wt_updates.append(gr.update(value=0.8))
            stage1_update = (
                gr.update(value=p["default_stage1_model"])
                if p.get("default_stage1_model")
                else gr.update()
            )
            quality_label = p.get("default_quality", "Faster (17 steps)")
            quality_total = QUALITY_PRESETS.get(quality_label, 17)
            switch_max = max(1, quality_total - 1)
            switch_update = (
                gr.update(
                    maximum=switch_max,
                    value=min(int(p["default_switch_step"]), switch_max),
                )
                if p.get("default_switch_step") is not None
                else gr.update(maximum=switch_max)
            )
            return (
                gr.update(value=p.get("default_model", "")),
                gr.update(value=p.get("default_prompt", "")),
                gr.update(value=p.get("default_prompt_negative", "")),
                gr.update(value=float(p.get("default_cfg_scale", 3.0))),
                gr.update(value=int(p.get("default_clip_skip", 1))),
                gr.update(value=p.get("default_sampler", "dpmpp_2m_sde_gpu")),
                gr.update(value=p.get("default_scheduler", "karras")),
                gr.update(value=quality_label),
                gr.update(value=p.get("default_resolution", "3:4 — 896 × 1152 (Retrato SDXL)")),
                gr.update(value=bool(p.get("default_two_stage", False))),
                stage1_update,
                switch_update,
                *chk_updates,
                *dd_updates,
                *wt_updates,
                f"✅ Preset '{preset_label}' aplicado. Si aún no descargas los archivos, pulsa 📥 Descargar preset.",
            )

        preset_outputs = [
            main_ckpt_dd,
            positive_in,
            negative_in,
            cfg_sl,
            clip_skip_sl,
            sampler_dd,
            scheduler_dd,
            quality_radio,
            resolution_dd,
            two_stage_chk,
            stage1_ckpt_dd,
            switch_step_sl,
            *lora_checks,
            *lora_dropdowns,
            *lora_weights,
            t2i_status,
        ]
        preset_dd.change(fn=apply_preset, inputs=[preset_dd], outputs=preset_outputs)

        def download_selected_preset(
            preset_label: str,
            manual_token: str,
            progress: gr.Progress = gr.Progress(),
        ) -> tuple[Any, ...]:
            p = presets.get(preset_label, {})
            if not p:
                return ("Preset no encontrado.", gr.update(), gr.update(), *[gr.update() for _ in range(NUM_LORA_SLOTS)])

            logs: list[str] = []
            civitai_token = resolve_civitai_token(manual_token or None)

            # 1. Checkpoint(s): en 2 etapas detecta si ya hay un modelo Illustrious y uno SDXL realista
            ckpt_folder = get_models_folder(comfy_dir, "Checkpoint")
            existing_ckpts = [
                f for f in ckpt_folder.rglob("*")
                if f.is_file() and f.suffix.lower() in {".safetensors", ".ckpt"} and f.stat().st_size > 1_000_000
            ]
            if p.get("smart_skip_checkpoints"):
                s1_name = p.get("default_stage1_model", "")
                s1_url = p.get("default_stage1_model_url", "")
                s1_src = p.get("default_stage1_model_source", "")
                ckpt_name = p.get("default_model", "")
                ckpt_url = p.get("default_model_url", "")
                ckpt_source = p.get("default_model_source", "")

                if len(existing_ckpts) >= 2:
                    names = ", ".join(f.name for f in existing_ckpts[:4])
                    logs.append(f"⏭️ Ya hay {len(existing_ckpts)} checkpoint(s) descargados ({names}) — solo se revisa el LoRA.")
                else:
                    existing_names = {f.name.lower() for f in existing_ckpts}
                    if s1_name and s1_url and s1_name.lower() not in existing_names:
                        dest = ckpt_folder / s1_name
                        ok, msg, _ = download_direct_url(
                            s1_url,
                            dest,
                            token=civitai_token if (s1_src == "civitai" and civitai_token) else None,
                            progress_cb=lambda ratio, text: progress(ratio, desc=text),
                        )
                        logs.append(msg)
                    if ckpt_name and ckpt_url and ckpt_name.lower() not in existing_names:
                        dest = ckpt_folder / ckpt_name
                        ok, msg, _ = download_direct_url(
                            ckpt_url,
                            dest,
                            token=civitai_token if (ckpt_source == "civitai" and civitai_token) else None,
                            progress_cb=lambda ratio, text: progress(ratio, desc=text),
                        )
                        logs.append(msg)
            else:
                ckpt_name = p.get("default_model", "")
                ckpt_url = p.get("default_model_url", "")
                ckpt_source = p.get("default_model_source", "")
                ckpt_needs_token = bool(p.get("default_model_requires_token", False))
                if ckpt_name and ckpt_url:
                    dest = ckpt_folder / ckpt_name
                    if dest.exists() and dest.stat().st_size > 1_000_000:
                        logs.append(f"⏭️ Checkpoint ya existe: {ckpt_name}")
                    elif ckpt_needs_token and not civitai_token:
                        logs.append(
                            f"⚠️ Falta CIVITAI_TOKEN para bajar {ckpt_name} (agrégalo en Secretos de Colab o en la pestaña Descargador CivitAI)."
                        )
                    else:
                        ok, msg, _ = download_direct_url(
                            ckpt_url,
                            dest,
                            token=civitai_token if (ckpt_source == "civitai" and civitai_token) else None,
                            progress_cb=lambda ratio, text: progress(ratio, desc=text),
                        )
                        logs.append(msg)

            # 2. LoRAs por defecto (ej. Hugging Face sin token)
            for linfo in p.get("default_loras", []):
                lname = linfo.get("name", "")
                lurl = linfo.get("url", "")
                lsource = linfo.get("source", "")
                if not (lname and lurl):
                    continue
                dest = get_models_folder(comfy_dir, "Lora") / lname
                if dest.exists() and dest.stat().st_size > 1_000_000:
                    logs.append(f"⏭️ LoRA ya existe: {lname}")
                else:
                    ok, msg, _ = download_direct_url(
                        lurl,
                        dest,
                        token=civitai_token if lsource == "civitai" else None,
                        progress_cb=lambda ratio, text: progress(ratio, desc=text),
                    )
                    logs.append(msg)

            ckpts, loras = get_model_choices()
            if ckpt_name and ckpt_name not in ckpts:
                ckpts = [ckpt_name] + ckpts
            lora_updates = [gr.update(choices=loras) for _ in range(NUM_LORA_SLOTS)]
            return ("\n".join(logs), gr.update(choices=ckpts), gr.update(choices=ckpts), *lora_updates)

        download_preset_btn.click(
            fn=download_selected_preset,
            inputs=[preset_dd, dl_token],
            outputs=[t2i_status, main_ckpt_dd, stage1_ckpt_dd, *lora_dropdowns],
        )

        def _btns_running() -> tuple[Any, Any, Any, Any]:
            return (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=True),
            )

        def _btns_idle() -> tuple[Any, Any, Any, Any]:
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False, value="⏸️ Pause"),
            )

        def run_continuous_loop(*args: Any):
            if controller.is_running:
                yield (
                    gr.update(),
                    gr.update(),
                    "Ya hay un bucle activo. Usa Skip, Pause o Stop.",
                    *_btns_running(),
                )
                return

            params = _collect_params(*args)
            controller.start(params)
            gen_count = 0

            try:
                yield (
                    gr.update(),
                    _format_gallery(controller.gallery_records),
                    "▶️ Iniciando bucle continuo...",
                    *_btns_running(),
                )
                while not controller.stop_event.is_set():
                    if controller.pause_event.is_set():
                        yield (
                            gr.update(),
                            _format_gallery(controller.gallery_records),
                            "⏸️ En pausa (modelo caliente en VRAM). Edita el prompt/parámetros y quita la pausa para continuar.",
                            *_btns_running(),
                        )
                        time.sleep(0.25)
                        continue

                    # Toma los parámetros MÁS recientes (permite editar mientras está en pausa o generando)
                    cfg_now = controller.get_params()
                    controller.skip_event.clear()
                    gen_count += 1
                    total_steps = cfg_now["steps"]
                    run_seed = resolve_seed(cfg_now["seed"])

                    if cfg_now["demo_mode"] or not client.is_alive():
                        skipped = False
                        for step in range(1, total_steps + 1):
                            if controller.stop_event.is_set():
                                break
                            if controller.skip_event.is_set():
                                skipped = True
                                break
                            while controller.pause_event.is_set() and not controller.stop_event.is_set():
                                yield (
                                    gr.update(),
                                    _format_gallery(controller.gallery_records),
                                    f"⏸️ Pausado en Step {step}/{total_steps} — edita y reanuda.",
                                    *_btns_running(),
                                )
                                time.sleep(0.2)

                            stage_label = (
                                "Etapa 1 (Pose)"
                                if (cfg_now["two_stage"] and step <= cfg_now["switch_step"])
                                else "Etapa 2 (Realista)"
                                if cfg_now["two_stage"]
                                else "SDXL"
                            )
                            frame = _make_demo_frame(
                                run_seed,
                                step,
                                total_steps,
                                stage_label,
                                cfg_now["width"],
                                cfg_now["height"],
                                cfg_now["positive"],
                            )
                            yield (
                                frame,
                                _format_gallery(controller.gallery_records),
                                f"🧪 [DEMO] Imagen #{gen_count} | {stage_label} | Step {step}/{total_steps} | Seed {run_seed}",
                                *_btns_running(),
                            )
                            time.sleep(0.12)

                        if controller.stop_event.is_set():
                            break
                        if skipped:
                            yield (
                                gr.update(),
                                _format_gallery(controller.gallery_records),
                                f"⏭️ Imagen #{gen_count} saltada. Generando siguiente...",
                                *_btns_running(),
                            )
                            continue

                        saved_path = _save_output_image(frame, run_seed)
                        controller.gallery_records.append(
                            {"path": saved_path, "seed": run_seed, "steps": total_steps, "params": cfg_now}
                        )
                        yield (
                            frame,
                            _format_gallery(controller.gallery_records),
                            f"✅ [DEMO] Imagen #{gen_count} guardada (Seed {run_seed}). Iniciando siguiente...",
                            *_btns_running(),
                        )
                        continue

                    # ---- MODO REAL COMFYUI ----
                    try:
                        face_names: list[str] = []
                        for fpath in extract_face_images(cfg_now["face_image"]):
                            effective_path = (
                                crop_face_to_square(
                                    fpath,
                                    x_pct=cfg_now["face_crop_x"],
                                    y_pct=cfg_now["face_crop_y"],
                                    zoom=cfg_now["face_crop_zoom"],
                                    rotate_deg=cfg_now["face_crop_rotate"],
                                )
                                if cfg_now["face_crop_enabled"]
                                else fpath
                            )
                            st = Path(effective_path).stat()
                            cache_key = (effective_path, st.st_size, int(st.st_mtime))
                            cached = controller.uploaded_face_cache.get(cache_key)
                            if cached:
                                face_names.append(cached)
                            else:
                                uploaded = client.upload_image(effective_path)
                                controller.uploaded_face_cache[cache_key] = uploaded
                                face_names.append(uploaded)

                        wf, run_seed = build_sdxl_workflow(
                            positive=cfg_now["positive"],
                            negative=cfg_now["negative"],
                            main_checkpoint=cfg_now["main_checkpoint"],
                            width=cfg_now["width"],
                            height=cfg_now["height"],
                            steps=total_steps,
                            cfg=cfg_now["cfg"],
                            sampler_name=cfg_now["sampler"],
                            scheduler=cfg_now["scheduler"],
                            seed=run_seed,
                            clip_skip=cfg_now["clip_skip"],
                            two_stage=cfg_now["two_stage"],
                            stage1_checkpoint=cfg_now["stage1_checkpoint"],
                            switch_step=cfg_now["switch_step"],
                            loras=cfg_now["loras"],
                            face_image_names=face_names,
                            instantid_weight=cfg_now["instantid_weight"],
                            instantid_controlnet_weight=cfg_now["instantid_cn_weight"],
                            faceid_weight=cfg_now["faceid_weight"],
                            freeu_enabled=cfg_now["freeu_enabled"],
                            freeu_b1=cfg_now["freeu_b1"],
                            freeu_b2=cfg_now["freeu_b2"],
                            freeu_s1=cfg_now["freeu_s1"],
                            freeu_s2=cfg_now["freeu_s2"],
                        )

                        shared: dict[str, Any] = {
                            "preview": None,
                            "step": 0,
                            "max": total_steps,
                            "node": "",
                            "results": [],
                            "error": None,
                            "done": False,
                        }

                        def _on_preview(img: Image.Image) -> None:
                            shared["preview"] = img

                        def _on_progress(val: int, mx: int, node: str) -> None:
                            if mx > 0:
                                shared["step"] = val
                                shared["max"] = mx
                            shared["node"] = node

                        def _worker() -> None:
                            try:
                                shared["results"] = client.run_workflow(
                                    wf,
                                    on_preview=_on_preview,
                                    on_progress=_on_progress,
                                    stop_event=controller.stop_event,
                                    skip_event=controller.skip_event,
                                )
                            except Exception as exc:
                                shared["error"] = str(exc)
                            finally:
                                shared["done"] = True

                        t = threading.Thread(target=_worker, daemon=True)
                        t.start()
                        while not shared["done"]:
                            yield (
                                shared["preview"] if shared["preview"] is not None else gr.update(),
                                _format_gallery(controller.gallery_records),
                                f"Imagen #{gen_count} | Step {shared['step']}/{shared['max']} | Seed {run_seed}",
                                *_btns_running(),
                            )
                            time.sleep(0.25)

                        if shared["error"]:
                            yield (
                                gr.update(),
                                _format_gallery(controller.gallery_records),
                                f"❌ Error en ComfyUI: {shared['error']}",
                                *_btns_idle(),
                            )
                            break

                        if controller.stop_event.is_set():
                            break
                        if controller.skip_event.is_set():
                            yield (
                                gr.update(),
                                _format_gallery(controller.gallery_records),
                                f"⏭️ Imagen #{gen_count} saltada. Generando siguiente...",
                                *_btns_running(),
                            )
                            continue

                        for item in shared["results"]:
                            if item["kind"] == "image":
                                img = Image.open(BytesIO(item["bytes"])).convert("RGB")
                                saved_path = _save_output_image(img, run_seed)
                                controller.gallery_records.append(
                                    {"path": saved_path, "seed": run_seed, "steps": total_steps, "params": cfg_now}
                                )
                                yield (
                                    img,
                                    _format_gallery(controller.gallery_records),
                                    f"✅ Imagen #{gen_count} lista (Seed {run_seed}). Iniciando siguiente...",
                                    *_btns_running(),
                                )
                    except Exception as exc:
                        yield (
                            gr.update(),
                            _format_gallery(controller.gallery_records),
                            f"❌ Error: {exc}",
                            *_btns_idle(),
                        )
                        break
            finally:
                controller.is_running = False
                yield (
                    gr.update(),
                    _format_gallery(controller.gallery_records),
                    "⏹️ Detenido.",
                    *_btns_idle(),
                )

        gen_btn.click(
            fn=run_continuous_loop,
            inputs=t2i_param_inputs,
            outputs=[preview_img, gallery, t2i_status, gen_btn, stop_btn, skip_btn, pause_btn],
        )

        def on_skip() -> str:
            # Solo marca skip_event: el worker envía POST /interrupt con el prompt_id exacto
            # una sola vez, evitando el doble interrupt que interrumpía la siguiente imagen.
            controller.skip()
            return "⏭️ Saltando imagen actual..."

        def on_pause_toggle() -> tuple[str, Any]:
            paused = controller.toggle_pause()
            if paused:
                return (
                    "⏸️ Pausa solicitada (el modelo sigue cargado en VRAM).",
                    gr.update(value="▶️ Reanudar"),
                )
            return (
                "▶️ Reanudando con los ajustes actuales...",
                gr.update(value="⏸️ Pause"),
            )

        def on_stop() -> tuple[str, Any, Any, Any, Any]:
            controller.stop()
            client.interrupt()
            return ("⏹️ Deteniendo bucle...", *_btns_idle())

        skip_btn.click(fn=on_skip, inputs=[], outputs=[t2i_status])
        pause_btn.click(fn=on_pause_toggle, inputs=[], outputs=[t2i_status, pause_btn])
        stop_btn.click(fn=on_stop, inputs=[], outputs=[t2i_status, gen_btn, stop_btn, skip_btn, pause_btn])

        def on_gallery_select(evt: gr.SelectData) -> str:
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[0]
            controller.selected_index = int(idx)
            rec = controller.gallery_records[controller.selected_index]
            return f"#{controller.selected_index + 1} seleccionada — Seed: {rec['seed']} | Steps: {rec['steps']}"

        gallery.select(fn=on_gallery_select, inputs=[], outputs=[selected_info])

        def on_use_seed() -> tuple[Any, str]:
            idx = controller.selected_index
            if idx is None or idx >= len(controller.gallery_records):
                return gr.update(), "Primero selecciona una imagen en la galería."
            seed_val = controller.gallery_records[idx]["seed"]
            if seed_val is None or int(seed_val) < 0:
                return gr.update(), "Esta imagen no tiene metadata de seed."
            return gr.update(value=seed_val), f"📌 Seed {seed_val} cargada."

        use_seed_btn.click(fn=on_use_seed, inputs=[], outputs=[seed_in, t2i_status])

        def on_load_settings() -> tuple[Any, ...]:
            idx = controller.selected_index
            if idx is None or idx >= len(controller.gallery_records):
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    "Primero selecciona una imagen en la galería.",
                )
            rec = controller.gallery_records[idx]
            p = rec["params"]
            if not p:
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    "Esta imagen fue cargada de disco (sin ajustes guardados en sesión; usa 📌 Usar esta Seed).",
                )
            return (
                gr.update(value=p["positive"]),
                gr.update(value=p["negative"]),
                gr.update(value=p["quality_label"]),
                gr.update(value=rec["seed"]),
                gr.update(value=p["cfg"]),
                gr.update(value=p["sampler"]),
                gr.update(value=p["scheduler"]),
                gr.update(value=p["two_stage"]),
                gr.update(value=p["switch_step"]),
                f"🔁 Ajustes de la imagen #{idx + 1} cargados (Seed {rec['seed']}).",
            )

        load_settings_btn.click(
            fn=on_load_settings,
            inputs=[],
            outputs=[
                positive_in,
                negative_in,
                quality_radio,
                seed_in,
                cfg_sl,
                sampler_dd,
                scheduler_dd,
                two_stage_chk,
                switch_step_sl,
                t2i_status,
            ],
        )

        def on_pg_send(prompt_text: str) -> tuple[Any, Any, str]:
            text = (prompt_text or "").strip()
            if not text:
                return gr.update(), gr.update(), "Primero selecciona al menos un tag."
            return text, gr.update(selected="tab_t2i"), "✅ Prompt enviado a **T2I (SDXL)**."

        def on_pg_append(prompt_text: str, current_positive: str) -> tuple[Any, Any, str]:
            extra = (prompt_text or "").strip().strip(",")
            if not extra:
                return gr.update(), gr.update(), "Primero selecciona al menos un tag."
            base = (current_positive or "").strip().rstrip(",")
            combined = f"{base}, {extra}" if base else extra
            return combined, gr.update(selected="tab_t2i"), "➕ Tags agregados al prompt actual de **T2I (SDXL)**."

        def on_pg_reload() -> tuple[str, str]:
            catalog = load_prompt_tags()
            num_cats, num_tags = count_prompt_tags(catalog)
            return render_prompt_tags_html(catalog), f"🔄 Catálogo recargado ({num_cats} categorías, {num_tags} tags)."

        pg_send_btn.click(
            fn=on_pg_send,
            inputs=[pg_output],
            outputs=[positive_in, main_tabs, pg_status],
        )
        pg_append_btn.click(
            fn=on_pg_append,
            inputs=[pg_output, positive_in],
            outputs=[positive_in, main_tabs, pg_status],
        )
        pg_clear_tags_btn.click(
            fn=lambda: "🧹 Tags limpiados (tus campos **Custom** se mantienen intactos).",
            inputs=[],
            outputs=[pg_status],
            js="() => { if (window._sfPgClearTags) window._sfPgClearTags(); }",
        )
        pg_clear_all_btn.click(
            fn=lambda: ("", "", "", "", "", "", "", False, "🗑️ Todo limpiado (tags y campos Custom)."),
            inputs=[],
            outputs=[
                pg_custom_calidad,
                pg_custom_sujeto,
                pg_custom_accion,
                pg_custom_secundario,
                pg_custom_lugar,
                pg_custom_extras,
                pg_output,
                pg_break_chk,
                pg_status,
            ],
            js="() => { if (window._sfPgClearAll) window._sfPgClearAll(); }",
        )
        pg_reload_btn.click(
            fn=on_pg_reload,
            inputs=[],
            outputs=[pg_board, pg_status],
        )

        def on_pg_neg_send(neg_text: str) -> tuple[Any, Any, str]:
            text = (neg_text or "").strip()
            if not text:
                return gr.update(), gr.update(), "Primero selecciona al menos un tag negativo."
            return text, gr.update(selected="tab_t2i"), "✅ Negativo enviado a **T2I (SDXL)**."

        def on_pg_neg_append(neg_text: str, current_negative: str) -> tuple[Any, Any, str]:
            extra = (neg_text or "").strip().strip(",")
            if not extra:
                return gr.update(), gr.update(), "Primero selecciona al menos un tag negativo."
            base = (current_negative or "").strip().rstrip(",")
            combined = f"{base}, {extra}" if base else extra
            return combined, gr.update(selected="tab_t2i"), "➕ Tags negativos agregados en **T2I (SDXL)**."

        def on_pg_neg_reload() -> tuple[str, str]:
            catalog = load_negative_tags()
            total_tags = sum(len(v) for v in catalog.values() if isinstance(v, list))
            return render_negative_tags_html(catalog), f"🔄 Negativos recargados ({len(catalog)} categorías, {total_tags} tags)."

        pg_neg_send_btn.click(
            fn=on_pg_neg_send,
            inputs=[pg_neg_output],
            outputs=[negative_in, main_tabs, pg_neg_status],
        )
        pg_neg_append_btn.click(
            fn=on_pg_neg_append,
            inputs=[pg_neg_output, negative_in],
            outputs=[negative_in, main_tabs, pg_neg_status],
        )
        pg_neg_clear_btn.click(
            fn=lambda: "🧹 Tags negativos limpiados.",
            inputs=[],
            outputs=[pg_neg_status],
            js="() => { if (window._sfPgClearNeg) window._sfPgClearNeg(); }",
        )
        pg_neg_reload_btn.click(
            fn=on_pg_neg_reload,
            inputs=[],
            outputs=[pg_neg_board, pg_neg_status],
        )

        def on_send_to_i2v() -> tuple[Any, Any, str]:
            idx = controller.selected_index
            if idx is None or idx >= len(controller.gallery_records):
                return gr.update(), gr.update(), "Primero selecciona una imagen en la galería."
            rec = controller.gallery_records[idx]
            return (
                rec["path"],
                gr.update(selected="tab_i2v"),
                f"Imagen #{idx + 1} (Seed {rec['seed']}) recibida desde T2I.",
            )

        send_i2v_btn.click(
            fn=on_send_to_i2v,
            inputs=[],
            outputs=[i2v_image_in, main_tabs, i2v_status],
        )

        # ---- I2V (Wan 2.2) ----
        i2v_stop_event = threading.Event()

        def _i2v_btns_running() -> tuple[Any, Any]:
            return gr.update(visible=False), gr.update(visible=True)

        def _i2v_btns_idle() -> tuple[Any, Any]:
            return gr.update(visible=True), gr.update(visible=False)

        def _fmt_mmss(seconds: float) -> str:
            sec = max(0, int(seconds))
            m, s = divmod(sec, 60)
            return f"{m:02d}:{s:02d}"

        def run_i2v(
            img_path: str | None,
            positive: str,
            negative: str,
            width: int,
            height: int,
            length: int,
            fps: int,
            steps: int,
            cfg: float,
            shift: float,
            seed: int,
            free_vram: bool,
        ):
            if not img_path:
                yield None, "Sube o envía una imagen de entrada primero.", *_i2v_btns_idle()
                return
            if not client.is_alive():
                yield None, f"ComfyUI no está conectado en {client.base_url}.", *_i2v_btns_idle()
                return

            i2v_stop_event.clear()
            try:
                t_start = time.monotonic()
                if free_vram:
                    yield gr.update(), "🧹 Liberando VRAM de SDXL antes de cargar Wan 2.2...", *_i2v_btns_running()
                    client.free_memory()

                yield gr.update(), "📤 Subiendo imagen de entrada a ComfyUI...", *_i2v_btns_running()
                uploaded_name = client.upload_image(img_path)

                if WAN_TEMPLATE_PATH.exists():
                    wf, actual_seed = load_and_patch_wan_workflow(
                        WAN_TEMPLATE_PATH,
                        image_name=uploaded_name,
                        positive=positive,
                        negative=negative,
                        width=int(width),
                        height=int(height),
                        length=int(length),
                        fps=int(fps),
                        steps=int(steps),
                        cfg=float(cfg),
                        seed=int(seed),
                    )
                else:
                    wf, actual_seed = build_wan_i2v_workflow(
                        image_name=uploaded_name,
                        positive=positive,
                        negative=negative,
                        width=int(width),
                        height=int(height),
                        length=int(length),
                        fps=int(fps),
                        steps=int(steps),
                        cfg=float(cfg),
                        shift=float(shift),
                        seed=int(seed),
                    )

                node_titles = {
                    nid: (node.get("_meta", {}).get("title") or node.get("class_type") or f"Nodo {nid}")
                    for nid, node in wf.items()
                }

                shared: dict[str, Any] = {
                    "stage": "Preparando workflow...",
                    "step": 0,
                    "max": int(steps),
                    "stage_start": time.monotonic(),
                    "sampling_start": None,
                    "sampler_index": 0,  # 1 = High Noise, 2 = Low Noise
                    "last_node": "",
                    "results": [],
                    "error": None,
                    "done": False,
                }

                def _on_progress(val: int, mx: int, node: str) -> None:
                    if node and node != shared["last_node"]:
                        shared["last_node"] = node
                        title = node_titles.get(node, f"Nodo {node}")
                        shared["stage"] = title
                        shared["stage_start"] = time.monotonic()
                        shared["step"] = 0
                        tl = title.lower()
                        if "high noise" in tl:
                            shared["sampler_index"] = 1
                            if shared["sampling_start"] is None:
                                shared["sampling_start"] = time.monotonic()
                        elif "low noise" in tl:
                            shared["sampler_index"] = 2
                            if shared["sampling_start"] is None:
                                shared["sampling_start"] = time.monotonic()
                    if mx > 0:
                        shared["step"] = val
                        shared["max"] = mx

                def _worker() -> None:
                    try:
                        shared["results"] = client.run_workflow(
                            wf,
                            on_progress=_on_progress,
                            stop_event=i2v_stop_event,
                        )
                    except Exception as exc:
                        shared["error"] = str(exc)
                    finally:
                        shared["done"] = True

                t = threading.Thread(target=_worker, daemon=True)
                t.start()

                while not shared["done"]:
                    elapsed = time.monotonic() - t_start
                    elapsed_str = _fmt_mmss(elapsed)
                    step = shared["step"]
                    mx = shared["max"]
                    stage = shared["stage"]
                    if mx > 0 and step > 0:
                        stage_elapsed = time.monotonic() - shared["stage_start"]
                        sec_per_step = stage_elapsed / step
                        eta_stage = sec_per_step * max(0, mx - step)
                        eta_stage_str = _fmt_mmss(eta_stage)

                        if shared["sampler_index"] == 1:
                            # Falta el resto de High Noise + todo Low Noise + pequeño margen para VAE/Video
                            total_steps_left = max(0, mx - step) + mx
                            eta_total_str = _fmt_mmss(sec_per_step * total_steps_left + 15)
                        elif shared["sampler_index"] == 2:
                            eta_total_str = _fmt_mmss(eta_stage + 15)
                        else:
                            eta_total_str = eta_stage_str

                        msg = (
                            f"🎬 {stage} | Step {step}/{mx}\n"
                            f"⏱️ Transcurrido: {elapsed_str} | ⏳ ETA etapa: {eta_stage_str} | ETA total: {eta_total_str} | Seed: {actual_seed}"
                        )
                    else:
                        msg = (
                            f"🎬 {stage}\n"
                            f"⏱️ Transcurrido: {elapsed_str} | ⏳ ETA: calculando... | Seed: {actual_seed}"
                        )
                    yield gr.update(), msg, *_i2v_btns_running()
                    time.sleep(0.5)

                total_str = _fmt_mmss(time.monotonic() - t_start)
                if i2v_stop_event.is_set():
                    if free_vram:
                        client.free_memory()
                    yield gr.update(), f"⏹️ Video cancelado tras {total_str}.", *_i2v_btns_idle()
                    return

                if shared["error"]:
                    yield None, f"❌ Error en I2V tras {total_str}: {shared['error']}", *_i2v_btns_idle()
                    return

                for item in shared["results"]:
                    if item["kind"] == "video":
                        suffix = Path(item["filename"]).suffix or ".mp4"
                        out_path = OUTPUTS_DIR / f"rv_i2v_{int(time.time() * 1000)}_{actual_seed}{suffix}"
                        out_path.write_bytes(item["bytes"])
                        if free_vram:
                            client.free_memory()
                        yield (
                            str(out_path),
                            f"✅ Video generado en {total_str} (Seed {actual_seed}) — guardado en {out_path.name} (RAM/VRAM liberada)",
                            *_i2v_btns_idle(),
                        )
                        return

                if free_vram:
                    client.free_memory()
                yield None, f"ComfyUI terminó en {total_str} pero no devolvió ningún archivo de video.", *_i2v_btns_idle()
            except Exception as exc:
                yield None, f"❌ Error en I2V: {exc}", *_i2v_btns_idle()

        def on_i2v_stop() -> tuple[str, Any, Any]:
            i2v_stop_event.set()
            return ("⏹️ Cancelando generación de video...", *_i2v_btns_idle())

        i2v_stop_btn.click(
            fn=on_i2v_stop,
            inputs=[],
            outputs=[i2v_status, i2v_gen_btn, i2v_stop_btn],
        )

        def download_wan_models(
            manual_token: str,
            progress: gr.Progress = gr.Progress(),
        ) -> str:
            base = Path(comfy_dir) / "models"
            civitai_token = resolve_civitai_token(manual_token or None)
            targets = [
                (
                    "https://civitai.red/api/download/models/2780280?fileId=2666526",
                    base / "diffusion_models" / "wan22RemixT2VI2V_i2vHighV30-Q3_K_M.gguf",
                    True,
                ),
                (
                    "https://civitai.red/api/download/models/2780181?fileId=2666411",
                    base / "diffusion_models" / "wan22RemixT2VI2V_i2vLowV30-Q3_K_M.gguf",
                    True,
                ),
                (
                    "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf",
                    base / "text_encoders" / "umt5-xxl-encoder-Q4_K_M.gguf",
                    False,
                ),
                (
                    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
                    base / "vae" / "wan_2.1_vae.safetensors",
                    False,
                ),
                (
                    "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors",
                    base / "clip_vision" / "clip_vision_h.safetensors",
                    False,
                ),
            ]
            logs: list[str] = []
            for url, dest, needs_token in targets:
                if dest.exists() and dest.stat().st_size > 1_000_000:
                    logs.append(f"⏭️ Ya existe: {dest.name}")
                    continue
                if needs_token and not civitai_token:
                    logs.append(
                        f"⚠️ Falta CIVITAI_TOKEN para bajar {dest.name} (agrégalo en Secretos de Colab o en la pestaña Descargador CivitAI)."
                    )
                    continue
                ok, msg, _ = download_direct_url(
                    url,
                    dest,
                    token=civitai_token if needs_token else None,
                    progress_cb=lambda ratio, text: progress(ratio, desc=text),
                )
                logs.append(msg)
            return "\n".join(logs)

        i2v_dl_btn.click(
            fn=download_wan_models,
            inputs=[dl_token],
            outputs=[i2v_status],
        )

        i2v_gen_btn.click(
            fn=run_i2v,
            inputs=[
                i2v_image_in,
                i2v_positive,
                i2v_negative,
                i2v_width,
                i2v_height,
                i2v_length,
                i2v_fps,
                i2v_steps,
                i2v_cfg,
                i2v_shift,
                i2v_seed,
                i2v_free_vram,
            ],
            outputs=[i2v_video_out, i2v_status, i2v_gen_btn, i2v_stop_btn],
        )

        def download_identity_models(progress: gr.Progress = gr.Progress()) -> str:
            base = Path(comfy_dir) / "models"
            targets = [
                (
                    "https://huggingface.co/InstantX/InstantID/resolve/main/ip-adapter.bin",
                    base / "instantid" / "ip-adapter.bin",
                ),
                (
                    "https://huggingface.co/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors",
                    base / "controlnet" / "diffusion_pytorch_model.safetensors",
                ),
                (
                    "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl.bin",
                    base / "ipadapter" / "ip-adapter-faceid-plusv2_sdxl.bin",
                ),
                (
                    "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl_lora.safetensors",
                    base / "loras" / "ip-adapter-faceid-plusv2_sdxl_lora.safetensors",
                ),
                (
                    "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors",
                    base / "clip_vision" / "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
                ),
            ]
            logs: list[str] = []
            for url, dest in targets:
                if dest.exists() and dest.stat().st_size > 1_000_000:
                    logs.append(f"⏭️ Ya existe: {dest.name}")
                    continue
                ok, msg, _ = download_direct_url(
                    url,
                    dest,
                    progress_cb=lambda ratio, text: progress(ratio, desc=text),
                )
                logs.append(msg)

            # Descargar y extraer antelopev2 (corrige carpeta anidada antelopev2/antelopev2/)
            ant_dir = base / "insightface" / "models" / "antelopev2"
            nested = ant_dir / "antelopev2"
            if nested.is_dir():
                for f in nested.iterdir():
                    target = ant_dir / f.name
                    if not target.exists():
                        f.rename(target)
                try:
                    nested.rmdir()
                except Exception:
                    pass
            if not list(ant_dir.glob("*.onnx")):
                zip_dest = base / "insightface" / "models" / "antelopev2.zip"
                ok, msg, _ = download_direct_url(
                    "https://github.com/deepinsight/insightface/releases/download/model-zoo/antelopev2.zip",
                    zip_dest,
                    progress_cb=lambda ratio, text: progress(ratio, desc=text),
                )
                if ok and zip_dest.exists():
                    with zipfile.ZipFile(zip_dest, "r") as zf:
                        zf.extractall(base / "insightface" / "models")
                    if nested.is_dir():
                        for f in nested.iterdir():
                            target = ant_dir / f.name
                            if not target.exists():
                                f.rename(target)
                    logs.append(f"✅ antelopev2 listo en {ant_dir}")
                else:
                    logs.append(msg)
            else:
                logs.append("⏭️ Ya existe: antelopev2 (*.onnx)")
            return "\n".join(logs)

        dl_identity_btn.click(
            fn=download_identity_models,
            inputs=[],
            outputs=[identity_dl_status],
        )

        def on_use_last_frame(video_path: str | None) -> tuple[Any, str]:
            frame_path, msg = extract_last_frame(video_path or "")
            if not frame_path:
                return gr.update(), msg
            return frame_path, msg

        i2v_last_frame_btn.click(
            fn=on_use_last_frame,
            inputs=[i2v_video_out],
            outputs=[i2v_image_in, i2v_status],
        )

        # ---- Unir Videos ----
        merge_state: dict[str, Any] = {
            "available": scan_output_videos(OUTPUTS_DIR),
            "queue": [],
        }

        def refresh_merge_videos() -> tuple[Any, Any]:
            paths = scan_output_videos(OUTPUTS_DIR)
            merge_state["available"] = paths
            return build_video_gallery(paths), f"🔄 {len(paths)} video(s) en outputs/."

        def on_merge_pick_output(evt: gr.SelectData) -> tuple[Any, Any, str]:
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[0]
            idx = int(idx)
            avail = merge_state["available"]
            if 0 <= idx < len(avail):
                chosen = avail[idx]
                merge_state["queue"].append(chosen)
                return (
                    build_video_gallery(merge_state["queue"], numbered=True),
                    chosen,
                    f"➕ Agregado #{len(merge_state['queue'])}: {Path(chosen).name}",
                )
            return gr.update(), gr.update(), "Selección inválida."

        def on_merge_upload_add(uploaded_files: Any) -> tuple[Any, Any, Any, str]:
            if not uploaded_files:
                return gr.update(), gr.update(), None, gr.update()
            added = 0
            last_path = None
            for x in uploaded_files:
                p = x["name"] if isinstance(x, dict) and "name" in x else getattr(x, "name", str(x))
                if p and Path(p).exists():
                    merge_state["queue"].append(p)
                    last_path = p
                    added += 1
            if added == 0:
                return gr.update(), gr.update(), None, "No se pudieron leer los videos subidos."
            # Devuelve None en merge_upload para dejar la caja limpia y aceptar el siguiente drag & drop.
            return (
                build_video_gallery(merge_state["queue"], numbered=True),
                last_path if last_path else gr.update(),
                None,
                f"➕ {added} video(s) agregados (total en cola: {len(merge_state['queue'])}). Ya puedes arrastrar otro.",
            )

        def on_merge_undo() -> tuple[Any, str]:
            if not merge_state["queue"]:
                return [], "La cola ya está vacía."
            removed = merge_state["queue"].pop()
            return (
                build_video_gallery(merge_state["queue"], numbered=True),
                f"↩️ Quitado: {Path(removed).name} (quedan {len(merge_state['queue'])}).",
            )

        def on_merge_clear() -> tuple[Any, str]:
            merge_state["queue"] = []
            return [], "🗑️ Cola limpiada."

        def on_merge_preview_queue(evt: gr.SelectData) -> Any:
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[0]
            idx = int(idx)
            q = merge_state["queue"]
            if 0 <= idx < len(q):
                return q[idx]
            return gr.update()

        def run_merge(
            trim_frames: int,
            crossfade_sec: float,
        ) -> tuple[Any, str]:
            out_path, msg = stitch_videos(
                list(merge_state["queue"]),
                trim_frames=int(trim_frames),
                crossfade_sec=float(crossfade_sec),
            )
            return out_path, msg

        merge_refresh_btn.click(fn=refresh_merge_videos, inputs=[], outputs=[merge_outputs_gal, merge_status])
        merge_tab.select(fn=refresh_merge_videos, inputs=[], outputs=[merge_outputs_gal, merge_status])
        merge_outputs_gal.select(
            fn=on_merge_pick_output,
            inputs=[],
            outputs=[merge_queue_gal, merge_video_out, merge_status],
        )
        merge_upload.upload(
            fn=on_merge_upload_add,
            inputs=[merge_upload],
            outputs=[merge_queue_gal, merge_video_out, merge_upload, merge_status],
        )
        merge_queue_gal.select(fn=on_merge_preview_queue, inputs=[], outputs=[merge_video_out])
        merge_undo_btn.click(fn=on_merge_undo, inputs=[], outputs=[merge_queue_gal, merge_status])
        merge_clear_btn.click(fn=on_merge_clear, inputs=[], outputs=[merge_queue_gal, merge_status])
        merge_btn.click(
            fn=run_merge,
            inputs=[merge_trim_sl, merge_fade_sl],
            outputs=[merge_video_out, merge_status],
        )

        # ---- Galería dedicada (Output) ----
        gal_state: dict[str, Any] = {
            "items": scan_output_images(OUTPUTS_DIR),
            "selected_path": None,
        }

        def refresh_dedicated_gallery() -> tuple[Any, str]:
            items = scan_output_images(OUTPUTS_DIR)
            gal_state["items"] = items
            gal_state["selected_path"] = None
            return items, f"{len(items)} imagen(es) encontradas en output."

        def on_dedicated_select(evt: gr.SelectData) -> str:
            idx = evt.index
            if isinstance(idx, (list, tuple)):
                idx = idx[0]
            idx = int(idx)
            items = gal_state["items"]
            if 0 <= idx < len(items):
                path_str, name = items[idx]
                gal_state["selected_path"] = path_str
                p = Path(path_str)
                mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0.0
                return f"{name} ({mb:.2f} MB) — {path_str}"
            return "Selección inválida."

        def on_dedicated_send_i2v() -> tuple[Any, Any, str]:
            path_str = gal_state.get("selected_path")
            if not path_str or not Path(path_str).exists():
                return gr.update(), gr.update(), "Primero selecciona una imagen en la pestaña Galería."
            return (
                path_str,
                gr.update(selected="tab_i2v"),
                f"Imagen recibida desde Galería: {Path(path_str).name}",
            )

        gal_refresh_btn.click(fn=refresh_dedicated_gallery, inputs=[], outputs=[gal_full, gal_selected_info])
        gal_tab.select(fn=refresh_dedicated_gallery, inputs=[], outputs=[gal_full, gal_selected_info])
        gal_full.select(fn=on_dedicated_select, inputs=[], outputs=[gal_selected_info])
        gal_send_i2v_btn.click(
            fn=on_dedicated_send_i2v,
            inputs=[],
            outputs=[i2v_image_in, main_tabs, i2v_status],
        )

        # ---- Descargador CivitAI ----
        def run_download(
            model_id: str,
            model_type: str,
            manual_token: str,
            progress: gr.Progress = gr.Progress(),
        ) -> tuple[Any, ...]:
            def _cb(ratio: float, msg: str) -> None:
                progress(ratio, desc=msg)

            ok, msg, _ = download_from_civitai(
                model_id=model_id,
                model_type=model_type,
                comfy_dir=comfy_dir,
                manual_token=manual_token or None,
                progress_cb=_cb,
            )
            ckpts, loras = get_model_choices()
            lora_updates = [gr.update(choices=loras) for _ in range(NUM_LORA_SLOTS)]
            status_text = msg if ok else msg
            return (
                status_text,
                gr.update(choices=ckpts),
                gr.update(choices=ckpts),
                *lora_updates,
            )

        quick_jugg_btn.click(
            fn=lambda: ("348913", "Checkpoint"),
            inputs=[],
            outputs=[dl_model_id, dl_type],
        )
        quick_realvis_btn.click(
            fn=lambda: ("789646", "Checkpoint"),
            inputs=[],
            outputs=[dl_model_id, dl_type],
        )
        quick_illus_btn.click(
            fn=lambda: ("1684946", "Checkpoint"),
            inputs=[],
            outputs=[dl_model_id, dl_type],
        )

        dl_btn.click(
            fn=run_download,
            inputs=[dl_model_id, dl_type, dl_token],
            outputs=[dl_status, main_ckpt_dd, stage1_ckpt_dd, *lora_dropdowns],
        )

        def restart_comfy_with_mode(use_cache_none: bool) -> str:
            comfy_path = Path(comfy_dir)
            if not (comfy_path / "main.py").exists():
                return f"⚠️ No se encontró `main.py` en `{comfy_path}`."

            # Detiene el proceso anterior si existe
            old_proc = proc_state.get("proc")
            if old_proc is not None and old_proc.poll() is None:
                old_proc.terminate()
                try:
                    old_proc.wait(timeout=8)
                except Exception:
                    old_proc.kill()
                    try:
                        old_proc.wait(timeout=4)
                    except Exception:
                        pass
            else:
                # Si ComfyUI estaba corriendo fuera de proc_state, pide liberar memoria
                client.free_memory()

            cmd = [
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
                cmd.append(f"--{vram_mode}")
            if use_cache_none:
                cmd.append("--cache-none")

            proc_state["cache_none"] = bool(use_cache_none)
            proc_state["proc"] = subprocess.Popen(
                cmd,
                cwd=str(comfy_path),
                stdout=sys.stdout,
                stderr=sys.stderr,
            )

            # Espera a que vuelva a responder sin tumbar Gradio ni la celda de Colab
            for _ in range(60):
                if proc_state["proc"].poll() is not None:
                    return "❌ ComfyUI se cerró al reiniciar. Revisa el log en la celda."
                if client.is_alive(timeout=1.5):
                    return get_status_banner()
                time.sleep(1.5)
            return "⚠️ ComfyUI tardó demasiado en responder tras reiniciar."

        restart_comfy_btn.click(
            fn=restart_comfy_with_mode,
            inputs=[cache_none_chk],
            outputs=[status_md],
        )

        def on_app_load() -> tuple[Any, Any]:
            controller.gallery_records = load_output_records(OUTPUTS_DIR)
            controller.selected_index = None
            items = scan_output_images(OUTPUTS_DIR)
            gal_state["items"] = items
            gal_state["selected_path"] = None
            return _format_gallery(controller.gallery_records), items

        demo.load(
            fn=on_app_load,
            inputs=[],
            outputs=[gallery, gal_full],
        )

    return demo
