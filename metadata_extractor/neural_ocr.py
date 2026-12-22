"""Pluggable neural OCR engines for Sanskrit/Devanagari pages.

Engines (chosen with --neural-ocr, in fallback order 'auto' = indra,
mitra, sansar):

  indra   one-code/indra-ocr — 1M-param ONNX pipeline, no PyTorch,
          ~114 MB download, roughly a second per page on CPU.  Fastest
          option; Devanagari is supported but the model is not
          Sanskrit-tuned.
  mitra   buddhist-nlp/mitra-sanskrit-ocr — 0.7B Sanskrit-specific
          fine-tune of Surya-OCR-2 (~1.7% character error).  Runs
          through the surya CLI: a vLLM server (GPU) or the llama.cpp
          GGUF build (CPU).  Requires 'pip install "surya-ocr==0.22.1"'
          plus one of the two backends.
  sansar  MuseMesh/sansar-ocr-2b — 2.2B vision-language model
          (~4.5 GB, best single-page accuracy, needs torch; slow on
          CPU, seconds per page on a GPU).

All engines are Devanagari-only overrides: pages without Devanagari keep
their Tesseract reading, and any engine that fails to load or errors out
silently falls back (auto falls to the next engine, a chosen engine falls
to Tesseract).  The better of the neural and Tesseract readings is chosen
by garble score, so a bad neural page never replaces a good Tesseract one.
"""

import io
import os
import shutil
import tempfile

CHOICE = "off"          # off | auto | indra | mitra | sansar
ENABLED = False
_FAILED = set()         # engines that failed to load this run

INDRA_MODEL_DIR = ""
MITRA_GGUF_REPO = "buddhist-nlp/mitra-sanskrit-ocr-gguf"
MITRA_GGUF_MODEL_FILE = "mitra-sanskrit-ocr.gguf"
MITRA_GGUF_MMPROJ_FILE = "mitra-sanskrit-mmproj.gguf"

MITRA_VLLM_URL = os.environ.get("SURYA_INFERENCE_URL", "")
MITRA_GGUF_REPO_ENV = os.environ.get("SURYA_GGUF_REPO", "")


def set_engine(choice: str):
    global CHOICE, ENABLED
    CHOICE = choice
    ENABLED = choice != "off"


def set_mitra_vllm_url(url: str):
    global MITRA_VLLM_URL
    MITRA_VLLM_URL = url


def engine_order() -> list:
    if CHOICE == "off":
        return []
    if CHOICE == "auto":
        return ["indra", "mitra", "sansar"]
    order = [CHOICE]
    if CHOICE == "mitra":
        order.append("indra")
    elif CHOICE == "sansar":
        order.append("indra")
    return order


# ----------------------------------------------------------------- indra

_indra_conv = None


def _indra_available() -> bool:
    if "indra" in _FAILED:
        return False
    try:
        import importlib.util
        return importlib.util.find_spec("indra_ocr") is not None
    except Exception:
        return False


def _load_indra():
    global _indra_conv
    if _indra_conv is not None:
        return _indra_conv
    try:
        import indra_ocr
        kwargs = {}
        if INDRA_MODEL_DIR:
            kwargs["path"] = INDRA_MODEL_DIR
        _indra_conv = indra_ocr.load(**kwargs)
        return _indra_conv
    except Exception:
        _FAILED.add("indra")
        return None


def _indra_ocr_png(png_bytes: bytes) -> str:
    conv = _load_indra()
    if conv is None:
        return ""
    try:
        import cv2
        import numpy as np
        arr = np.frombuffer(png_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return ""
        page = conv.ocr(img)
        return (getattr(page, "text", "") or "").strip()
    except Exception:
        return ""


# ----------------------------------------------------------------- mitra

def _mitra_available() -> bool:
    if "mitra" in _FAILED:
        return False
    if not shutil.which("surya_ocr"):
        return False
    return bool(MITRA_VLLM_URL or MITRA_GGUF_REPO_ENV)


def _mitra_ocr_png(png_bytes: bytes) -> str:
    if not _mitra_available():
        return ""
    env = dict(os.environ)
    if MITRA_VLLM_URL:
        env["SURYA_INFERENCE_BACKEND"] = "vllm"
        env["SURYA_INFERENCE_URL"] = MITRA_VLLM_URL
    else:
        env.setdefault("SURYA_GGUF_REPO", MITRA_GGUF_REPO)
        env.setdefault("SURYA_GGUF_MODEL_FILE", MITRA_GGUF_MODEL_FILE)
        env.setdefault("SURYA_GGUF_MMPROJ_FILE", MITRA_GGUF_MMPROJ_FILE)
        env.setdefault("LLAMA_CPP_EXTRA_ARGS", "--image-max-tokens 6144")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            png_path = os.path.join(tmp, "page.png")
            with open(png_path, "wb") as fh:
                fh.write(png_bytes)
            import subprocess
            subprocess.run(["surya_ocr", png_path], cwd=tmp, env=env,
                           check=True, timeout=600,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            texts = []
            for root, _dirs, files in os.walk(tmp):
                for name in sorted(files):
                    if name.endswith((".md", ".txt")) and name != "page.png":
                        with open(os.path.join(root, name),
                                  encoding="utf-8") as fh:
                            texts.append(fh.read())
            return "\n".join(t for t in texts if t).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------- sansar

SANSAR_MODEL_ID = "MuseMesh/sansar-ocr-2b"
SANSAR_REVISION = "v0.1.0"
SANSAR_PROMPT = ("Transcribe all the text printed on this page exactly as "
                 "printed, in reading order, line by line. Output only the text.")
SANSAR_MAX_NEW_TOKENS = 3072

_sansar_state = None


def _sansar_available() -> bool:
    if "sansar" in _FAILED:
        return False
    try:
        import importlib.util
        return all(importlib.util.find_spec(m) is not None
                   for m in ("torch", "transformers", "PIL", "numpy"))
    except Exception:
        return False


def _load_sansar():
    global _sansar_state
    if _sansar_state is not None:
        return _sansar_state
    if not _sansar_available():
        _FAILED.add("sansar")
        return None
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        print(f"Loading Sansar OCR model ({SANSAR_MODEL_ID}) — first run "
              "downloads ~4.5 GB ...", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            torch.zeros(1, dtype=torch.bfloat16)
            dtype = torch.bfloat16
        except Exception:
            dtype = torch.float32
        model = AutoModelForImageTextToText.from_pretrained(
            SANSAR_MODEL_ID, revision=SANSAR_REVISION, dtype=dtype
        ).to(device).eval()
        processor = AutoProcessor.from_pretrained(
            SANSAR_MODEL_ID, revision=SANSAR_REVISION)
        if device == "cpu":
            print("  WARNING: no GPU found — Sansar OCR runs on CPU and is "
                  "slow (minutes per page). Consider --neural-ocr indra.",
                  flush=True)
        _sansar_state = {"model": model, "processor": processor,
                         "device": device}
        return _sansar_state
    except Exception as exc:
        print(f"  Sansar OCR unavailable ({exc.__class__.__name__}); "
              "falling back.", flush=True)
        _FAILED.add("sansar")
        return None


def _sansar_prepare(image):
    """Page prep matching the model card: crop near-white margins, fit
    within 1.8 MP, sides multiple of 32."""
    img = image.convert("RGB")
    w, h = img.size
    px = img.load()
    x0, y0, x1, y1 = 0, 0, w, h

    def row_white(y):
        n = sum(1 for x in range(0, w, max(1, w // 100))
                if sum(px[x, y][:3]) > 720)
        return n > 0.98 * (w // max(1, w // 100))

    def col_white(x):
        n = sum(1 for y in range(0, h, max(1, h // 100))
                if sum(px[x, y][:3]) > 720)
        return n > 0.98 * (h // max(1, h // 100))

    while y0 < h - 1 and row_white(y0):
        y0 += 1
    while y1 > y0 + 1 and row_white(y1 - 1):
        y1 -= 1
    while x0 < w - 1 and col_white(x0):
        x0 += 1
    while x1 > x0 + 1 and col_white(x1 - 1):
        x1 -= 1
    img = img.crop((x0, y0, x1, y1))
    w, h = img.size
    if w * h > 1_800_000:
        scale = (1_800_000 / (w * h)) ** 0.5
        img = img.resize((max(32, int(w * scale) // 32 * 32),
                          max(32, int(h * scale) // 32 * 32)))
    w, h = img.size
    return img.resize((max(32, w // 32 * 32), max(32, h // 32 * 32)))


def _sansar_ocr_png(png_bytes: bytes) -> str:
    state = _load_sansar()
    if state is None:
        return ""
    try:
        import torch
        from PIL import Image
        model, processor = state["model"], state["processor"]
        image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        image = _sansar_prepare(image)
        msgs = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": SANSAR_PROMPT}]}]
        prompt = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = processor(text=[prompt], images=[image],
                           return_tensors="pt").to(state["device"])
        out = model.generate(**inputs, max_new_tokens=SANSAR_MAX_NEW_TOKENS,
                             do_sample=False)
        return processor.tokenizer.decode(
            out[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True).strip()
    except Exception:
        return ""


# --------------------------------------------------------------- dispatch

_ENGINES = {"indra": (_indra_available, _indra_ocr_png),
            "mitra": (_mitra_available, _mitra_ocr_png),
            "sansar": (_sansar_available, _sansar_ocr_png)}


def ocr_png(png_bytes: bytes) -> str:
    """Best neural reading of one page across the enabled engines ('' when
    none produced text)."""
    for name in engine_order():
        avail, run = _ENGINES[name]
        if not avail():
            continue
        text = run(png_bytes)
        if text and text.strip():
            return text.strip()
        _FAILED.add(name)
    return ""


def refine(png_bytes: bytes, text: str, conf: float, words: int):
    """Neural pass over a Devanagari page; returns (text, conf, words) when
    a usable neural result exists, else None (caller keeps Tesseract's)."""
    if not ENABLED or CHOICE == "off":
        return None
    from . import fields
    t2 = ocr_png(png_bytes)
    if not t2 or not t2.strip():
        return None
    g1 = fields.garble_score(text or "")
    g2 = fields.garble_score(t2)
    n2 = len(t2.split())
    # The neural reading wins when it is at least as clean with comparable
    # yield, when it is clearly cleaner, or when Tesseract found nothing.
    if ((g2 <= g1 and n2 >= 0.5 * max(words, 1))
            or (g1 > 0.05 and g2 < 0.6 * g1)
            or len(text or "") < 10):
        conf2 = round(min(95.0, max(50.0, 95.0 - 800.0 * g2)), 1)
        return t2, conf2, n2
    return None
