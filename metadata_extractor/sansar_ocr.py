"""Sansar OCR 2B (MuseMesh/sansar-ocr-2b) — neural OCR for Sanskrit pages.

A 2.2B-parameter vision-language model fine-tuned on printed Devanagari
Sanskrit book pages (median letter error rate ~1% vs ~9% for archive.org
OCR).  Used ONLY for pages whose text contains Devanagari; everything else
stays on Tesseract.  Strictly opt-in (--sansar-ocr) because the model is a
~4.5 GB download and CPU inference is slow; when it is unavailable or fails
the pipeline silently keeps the Tesseract result.

Page preparation and the transcription prompt follow the model card exactly
(crop near-white margins, fit within 1.8 MP with sides multiple of 32,
greedy decoding), preferring the repository's own ocr_page.py helper so the
preprocessing always matches training.
"""

import io

MODEL_ID = "MuseMesh/sansar-ocr-2b"
REVISION = "v0.1.0"
PROMPT = ("Transcribe all the text printed on this page exactly as printed, "
          "in reading order, line by line. Output only the text.")
MAX_NEW_TOKENS = 3072

ENABLED = False
_STATE = None
_FAILED = False


def set_enabled(flag: bool):
    global ENABLED
    ENABLED = bool(flag)


def available() -> bool:
    """True when torch and transformers are importable (no heavy import)."""
    if _FAILED:
        return False
    try:
        import importlib.util
        return all(importlib.util.find_spec(m) for m in
                   ("torch", "transformers", "PIL", "numpy"))
    except Exception:
        return False


def _load_helper():
    """Load ocr_page.py from the model repo (prepare_page + PROMPT)."""
    from huggingface_hub import hf_hub_download
    import importlib.util
    path = hf_hub_download(MODEL_ID, "ocr_page.py", revision=REVISION)
    spec = importlib.util.spec_from_file_location("sansar_ocr_page", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fallback_prepare(image):
    """Page prep with PIL alone when ocr_page.py cannot be fetched."""
    from PIL import Image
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


def load():
    """Load model + processor once; returns the state dict or None."""
    global _STATE, _FAILED
    if _STATE is not None:
        return _STATE
    if _FAILED or not available():
        return None
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        print("Loading Sansar OCR model (sansar-ocr-2b) — first run "
              "downloads ~4.5 GB ...", flush=True)
        helper = None
        try:
            helper = _load_helper()
        except Exception:
            helper = None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            torch.zeros(1, dtype=torch.bfloat16)
            dtype = torch.bfloat16
        except Exception:
            dtype = torch.float32
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=dtype).to(device).eval()
        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
        if device == "cpu":
            print("  WARNING: no GPU found — Sansar OCR runs on CPU and is "
                  "slow (minutes per page).", flush=True)
        _STATE = {"model": model, "processor": processor, "helper": helper,
                  "device": device}
        return _STATE
    except Exception as exc:
        print(f"  Sansar OCR unavailable ({exc.__class__.__name__}); "
              "using Tesseract only.", flush=True)
        _FAILED = True
        return None


def ocr_png(png_bytes: bytes) -> str | None:
    """Transcribe one page image; None when the model is unusable."""
    state = load()
    if state is None:
        return None
    try:
        import torch
        from PIL import Image
        model, processor = state["model"], state["processor"]
        helper = state["helper"]
        image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        if helper is not None:
            image = helper.prepare_page(image)
        else:
            image = _fallback_prepare(image)
        msgs = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = processor(text=[prompt], images=[image],
                           return_tensors="pt").to(state["device"])
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False)
        return processor.tokenizer.decode(
            out[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True).strip()
    except Exception:
        return None


def refine(png_bytes: bytes, text: str, conf: float, words: int):
    """Sansar pass over a Devanagari page; returns (text, conf, words) when
    it produced a usable result, else None (caller keeps Tesseract's)."""
    from . import fields
    from .text_sources import DEVANAGARI_CHAR_RE
    if not ENABLED or _FAILED:
        return None
    t2 = ocr_png(png_bytes)
    if not t2 or not t2.strip():
        return None
    g1 = fields.garble_score(text or "")
    g2 = fields.garble_score(t2)
    n2 = len(t2.split())
    # Sansar wins when it is at least as clean with comparable yield, when it
    # is clearly cleaner, or when Tesseract found (almost) nothing.
    if ((g2 <= g1 and n2 >= 0.5 * max(words, 1)) or (g1 > 0.05 and g2 < 0.6 * g1)
            or len(text or "") < 10):
        conf2 = round(min(95.0, max(50.0, 95.0 - 800.0 * g2)), 1)
        return t2, conf2, n2
    return None
