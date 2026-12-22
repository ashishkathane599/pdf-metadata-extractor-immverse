"""Scoped page scanning: first 15 + last 2 pages.

For every page in scope we collect:
  - embedded text (digital / hybrid PDFs)
  - OCR text (scanned pages with a rendered ink footprint but no text layer)
  - blank-page evidence (no text AND <0.2% dark pixels when rendered)
  - mean OCR word confidence (drives the Readablity column)
"""

import io
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pymupdf

OCR_LANGS = "san+eng"
OCR_DPI = 200
BLANK_INK_RATIO = 0.002
MIN_TEXT_CHARS = 40

_LANGS_WARNING = ""
_TESSERACT_CMD = None
_TESSERACT_PATH_OVERRIDE = ""
_TESSDATA_DIR_OVERRIDE = ""
_SAN_BEST_DIR = None
_SAN_BEST_CHECKED = False
DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
SAN_TRAINEDDATA_URLS = (
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/san.traineddata",
    "https://github.com/tesseract-ocr/tessdata_best/raw/main/san.traineddata",
    "https://cdn.statically.io/gh/tesseract-ocr/tessdata_best/main/san.traineddata",
)


def set_tesseract_path(path: str):
    """CLI override for the tesseract executable location."""
    global _TESSERACT_CMD, _TESSERACT_PATH_OVERRIDE
    _TESSERACT_PATH_OVERRIDE = path
    _TESSERACT_CMD = None


def set_tessdata_dir(path: str):
    """CLI override for the folder holding the high-quality Sanskrit model."""
    global _TESSDATA_DIR_OVERRIDE, _SAN_BEST_DIR, _SAN_BEST_CHECKED
    _TESSDATA_DIR_OVERRIDE = path
    _SAN_BEST_DIR = None
    _SAN_BEST_CHECKED = False


def tesseract_cmd() -> list | None:
    """Locate the tesseract executable: override -> PATH -> standard Windows
    install locations.  Returns the command prefix or None with a warning."""
    global _TESSERACT_CMD, _LANGS_WARNING
    if _TESSERACT_CMD is not None:
        return _TESSERACT_CMD
    exe = None
    if _TESSERACT_PATH_OVERRIDE:
        candidate = Path(_TESSERACT_PATH_OVERRIDE)
        if candidate.is_dir():
            candidate = candidate / "tesseract.exe"
        if candidate.exists():
            exe = str(candidate)
    if not exe:
        exe = shutil.which("tesseract")
    if not exe and os.name == "nt":
        env = os.environ
        bases = [
            Path(env.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
            Path(env.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
            Path(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tesseract-OCR" / "tesseract.exe",
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ]
        if env.get("TESSERACT_PATH"):
            bases.insert(0, Path(env["TESSERACT_PATH"]) / "tesseract.exe")
            bases.insert(0, Path(env["TESSERACT_PATH"]))
        for candidate in bases:
            try:
                if candidate.exists():
                    exe = str(candidate)
                    break
            except OSError:
                continue
    _TESSERACT_CMD = [exe] if exe else None
    if not exe:
        _LANGS_WARNING = (
            "tesseract not found on PATH or in standard install locations; "
            "OCR disabled - install Tesseract (UB-Mannheim build on Windows) "
            "or set TESSERACT_PATH to the tesseract.exe folder"
        )
    return _TESSERACT_CMD


def resolve_langs(requested: str) -> str:
    """Intersect requested tesseract languages with the installed ones.

    A missing language pack makes every tesseract call fail silently and
    empties all OCR-derived fields; falling back to what is installed keeps
    the pipeline alive (with a warning surfaced in the Excel Remarks).
    """
    global _LANGS_WARNING
    cmd = tesseract_cmd()
    if not cmd:
        return ""
    try:
        out = subprocess.run(
            cmd + ["--list-langs"], capture_output=True, timeout=30
        ).stdout.decode("utf-8", "replace")
        installed = {line.strip() for line in out.splitlines() if line.strip()}
        installed.discard("langs")
        installed.discard("osd")
    except Exception:
        _LANGS_WARNING = "tesseract not available; OCR disabled"
        return ""
    wanted = [part for part in re.split(r"[+,\s]+", requested) if part]
    usable = [lang for lang in wanted if lang in installed]
    if not usable:
        usable = ["eng"] if "eng" in installed else sorted(installed)[:1]
        _LANGS_WARNING = (
            f"requested OCR languages {requested} not installed; "
            f"falling back to '{usable[0] if usable else 'none'}' "
            f"(install tesseract-ocr-san / -hin / -mar for Devanagari)"
        )
    elif len(usable) < len(wanted):
        _LANGS_WARNING = (
            f"OCR languages {[w for w in wanted if w not in usable]} not "
            f"installed; using '{'+'.join(usable)}'"
        )
    return "+".join(usable)


def langs_warning() -> str:
    return _LANGS_WARNING


def sanskrit_tessdata_dir() -> str | None:
    """Folder with the high-quality (tessdata_best) Sanskrit model, or None.

    Search order: --tessdata-dir override, TESSDATA_BEST env var,
    <repo>/tessdata_best, <current dir>/tessdata_best.  When the model file is
    missing it is downloaded once (about 25 MB) so the improved Devanagari OCR
    works out of the box; a silent fallback keeps the pipeline running offline.
    """
    global _SAN_BEST_DIR, _SAN_BEST_CHECKED
    if _SAN_BEST_CHECKED:
        return _SAN_BEST_DIR
    _SAN_BEST_CHECKED = True
    candidates = []
    if _TESSDATA_DIR_OVERRIDE:
        candidates.append(Path(_TESSDATA_DIR_OVERRIDE))
    if os.environ.get("TESSDATA_BEST"):
        candidates.append(Path(os.environ["TESSDATA_BEST"]))
    pkg_root = Path(__file__).resolve().parent.parent
    candidates.append(pkg_root / "tessdata_best")
    candidates.append(Path.cwd() / "tessdata_best")
    for cand in candidates:
        if (cand / "san.traineddata").exists():
            _SAN_BEST_DIR = str(cand)
            return _SAN_BEST_DIR
    target = candidates[-2]
    try:
        target.mkdir(parents=True, exist_ok=True)
        print("Downloading high-quality Sanskrit OCR model (tessdata_best) ...", flush=True)
        _download_san_model(target / "san.traineddata")
        _SAN_BEST_DIR = str(target)
        print(f"  saved to {target}", flush=True)
    except Exception as exc:
        print("  Sanskrit model download failed "
              f"({exc.__class__.__name__}: {exc}); using the standard model",
              flush=True)
        print("  Manual fix: download", flush=True)
        print(f"    {SAN_TRAINEDDATA_URLS[0]}", flush=True)
        print(f"  and save it as {target / 'san.traineddata'}", flush=True)
        print("  (or pass --tessdata-dir pointing to a folder holding it)", flush=True)
        _SAN_BEST_DIR = None
    return _SAN_BEST_DIR


def _download_san_model(dest: Path) -> None:
    """Fetch san.traineddata with mirrors, retries and an SSL fallback.

    urllib honours HTTP(S)_PROXY environment variables automatically; the
    mirrors cover GitHub redirects (github.com/raw -> raw.githubusercontent)
    and, as a last resort, a certificate-verification-disabled context for
    machines whose corporate SSL inspection breaks the default opener.
    """
    import ssl
    import time

    tmp = dest.with_suffix(".part")
    attempts: list[tuple[str, ssl.SSLContext | None]] = []
    for url in SAN_TRAINEDDATA_URLS:
        attempts.append((url, None))
    for url in SAN_TRAINEDDATA_URLS:
        attempts.append((url, ssl._create_unverified_context()))
    last_exc: Exception | None = None
    for url, ctx in attempts:
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ctx))
        for retry in range(2):
            try:
                with opener.open(url, timeout=60) as resp, open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                if tmp.stat().st_size < 1_000_000:
                    raise ValueError("truncated download")
                tmp.replace(dest)
                if ctx is not None:
                    print("  warning: certificate verification was disabled "
                          "for this download", flush=True)
                return
            except Exception as exc:
                last_exc = exc
                if retry == 0:
                    time.sleep(2)
    raise last_exc  # type: ignore[misc]


def _ocr_tsv(png_bytes: bytes, langs: str, tessdata_dir: str | None = None) -> tuple[str, float, int]:
    """Run tesseract, return (text, mean word confidence 0-100, word count).

    Words are re-grouped into lines via the TSV block/par/line indexes so that
    title-page layout (standalone 'OF', 'BY <name>' lines) is preserved.
    """
    cmd = tesseract_cmd()
    if not cmd:
        return "", 0.0, 0
    # '-c tessedit_create_tsv=1' instead of the 'tsv' config file: a custom
    # --tessdata-dir would otherwise hide the installed configs directory
    extra = ["--tessdata-dir", tessdata_dir] if tessdata_dir else []
    proc = subprocess.run(
        cmd + extra + ["stdin", "stdout", "-l", langs, "--psm", "3",
                       "-c", "tessedit_create_tsv=1"],
        input=png_bytes, capture_output=True,
    )
    lines = proc.stdout.decode("utf-8", "replace").splitlines()
    grouped: dict[tuple, list[tuple[int, str]]] = {}
    confs, word_count = [], 0
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) < 12 or cols[-1].strip() == "":
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            continue
        if conf < 0:
            continue
        try:
            key = (int(cols[2]), int(cols[3]), int(cols[4]))
        except ValueError:
            key = (0, 0, len(grouped))
        grouped.setdefault(key, []).append((int(cols[5]), cols[11]))
        confs.append(conf)
        word_count += 1
    text_lines = []
    for key in sorted(grouped):
        words = [w for _, w in sorted(grouped[key])]
        text_lines.append(" ".join(words))
    text = "\n".join(text_lines)
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return text, mean_conf, word_count


def _ink_ratio(pix) -> float:
    sample = pix.color_topusage()
    # color_topusage returns (share, color); ink = 1 - share of dominant color
    return 1.0 - sample[0] if sample else 0.0


_DARK_TABLE = bytes(1 if v < 160 else 0 for v in range(256))


def _ink_ratio_grayscale(doc, page) -> float:
    """Cheap darkness measure on a small render (blank-page detection).

    The threshold table + bytes.translate/count keep this C-speed so that
    counting blanks across an entire multi-hundred-page scanned book is fast.
    """
    pix = page.get_pixmap(dpi=50, colorspace=pymupdf.csGRAY)
    dark = pix.samples.translate(_DARK_TABLE).count(1)
    total = pix.width * pix.height
    return dark / total if total else 0.0


class ScopedDoc:
    def __init__(self):
        self.pages = []          # list of dicts: number, text, ocr_text, blank, ocr_conf
        self.n_pages = 0
        self.error = ""          # "" | "password-protected" | "corrupt" | other message
        self.encrypted = False


def scope_indexes(n_pages: int) -> list[int]:
    """First 15 pages (blank gaps between front-matter pages often hide the
    title page and imprint) + last 2 pages."""
    head_limit = min(15, n_pages)
    head = list(range(head_limit))
    tail = list(range(max(head_limit, n_pages - 2), n_pages)) if n_pages > head_limit else []
    seen, out = set(), []
    for i in head + tail:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def scan_pdf(path: str, langs: str = OCR_LANGS, dpi: int = OCR_DPI) -> ScopedDoc:
    doc_info = ScopedDoc()
    langs = resolve_langs(langs)
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        doc_info.error = f"cannot open: {exc.__class__.__name__}"
        return doc_info

    if doc.needs_pass:
        doc_info.encrypted = True
        if not doc.authenticate(""):
            doc_info.error = "password-protected"
            doc.close()
            return doc_info

    try:
        doc_info.n_pages = doc.page_count
        for idx in scope_indexes(doc.page_count):
            page = doc[idx]
            text = (page.get_text() or "").strip()
            ink = _ink_ratio_grayscale(doc, page)
            blank = len(text) < 2 and ink < BLANK_INK_RATIO
            doc_info.pages.append({
                "number": idx,
                "text": text,
                "ocr_text": "",
                "ocr_conf": None,
                "blank": blank,
                "ink": ink,
            })

        # Second pass: OCR pages whose *effective* text (minus repeated
        # watermark/stamp lines printed on many pages) is too thin.
        repeated = _repeated_lines(doc_info)
        for entry in doc_info.pages:
            effective = "\n".join(
                line for line in entry["text"].splitlines()
                if " ".join(line.split()).strip().lower() not in repeated
            ).strip()
            needs_ocr = (
                not entry["blank"]
                and entry["ink"] >= BLANK_INK_RATIO
                and len(effective) < MIN_TEXT_CHARS
            )
            if needs_ocr:
                try:
                    page = doc[entry["number"]]
                    png = page.get_pixmap(dpi=dpi).tobytes("png")
                    ocr_text, conf, n_words = _ocr_tsv(png, langs)
                    ocr_text, conf, n_words = _sanskrit_refine(png, ocr_text, conf, n_words)
                    entry["ocr_text"] = ocr_text.strip()
                    entry["ocr_conf"] = round(conf, 1)
                    entry["ocr_words"] = n_words
                except Exception as exc:
                    entry["ocr_error"] = str(exc)
    except Exception as exc:
        doc_info.error = f"read error: {exc.__class__.__name__}"
    finally:
        doc.close()
    return doc_info


def full_text(doc_info: ScopedDoc) -> str:
    """Text (embedded + OCR) from the scoped pages, for signal mining.

    Notice pages (Google covers, library bookplates, dedications, publisher
    catalogues) are excluded: their donor names, honourees and other books'
    titles otherwise leak into the slip parser as book metadata."""
    chunks = []
    for p in doc_info.pages:
        page_text = "\n".join(c for c in [p["text"], p["ocr_text"]] if c)
        if not page_text.strip() or is_notice_page(page_text):
            continue
        if p["text"]:
            chunks.append(p["text"])
        if p["ocr_text"]:
            chunks.append(p["ocr_text"])
    return "\n".join(chunks)


def ocr_page_at(path: str, page_number: int, dpi: int = 300, langs: str = OCR_LANGS) -> tuple[str, float, int]:
    """Re-OCR a single page at a higher DPI (adaptive retry for low-confidence
    title pages).  Returns (text, mean word confidence, word count)."""
    doc = pymupdf.open(path)
    try:
        if doc.needs_pass and not doc.authenticate(""):
            return "", 0.0, 0
        pix = doc[page_number].get_pixmap(dpi=dpi)
        text, conf, n_words, _ = ocr_with_choice(pix.tobytes("png"), resolve_langs(langs))
        return text.strip(), conf, n_words
    except Exception:
        return "", 0.0, 0
    finally:
        doc.close()


def preprocess_png(png_bytes: bytes) -> bytes | None:
    """OpenCV cleanup for degraded scans: denoise, adaptive binarisation,
    deskew.  Returns None (caller keeps the raw image) when cv2 is missing or
    preprocessing fails — the feature is strictly optional."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    try:
        arr = np.frombuffer(png_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            return None
        img = cv2.medianBlur(img, 3)
        img = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15)
        coords = np.column_stack(np.where(img > 0))
        if len(coords) > 100:
            angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
            angle = -(90 + angle) if angle < -45 else -angle
            if 0.3 < abs(angle) < 15:
                h, w = img.shape
                matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                img = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        ok, buf = cv2.imencode(".png", img)
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _sanskrit_refine(png_bytes: bytes, text: str, conf: float, words: int) -> tuple[str, float, int]:
    """Second OCR pass for Devanagari pages.  With --sansar-ocr the neural
    Sansar OCR 2B model runs first; otherwise (or when it fails) the
    high-quality tessdata_best Sanskrit model.  The better of the two results
    (garble-penalised) is kept; silently skipped when no model is available."""
    from . import neural_ocr
    if neural_ocr.ENABLED and neural_ocr.CHOICE != "off":
        got = neural_ocr.refine(png_bytes, text, conf, words)
        if got is not None:
            return got
    best_dir = sanskrit_tessdata_dir()
    if not best_dir or not text or not DEVANAGARI_CHAR_RE.search(text):
        return text, conf, words
    try:
        t2, c2, n2 = _ocr_tsv(png_bytes, "san", tessdata_dir=best_dir)
    except Exception:
        return text, conf, words
    if not t2:
        return text, conf, words
    from . import fields
    g1, g2 = fields.garble_score(text), fields.garble_score(t2)
    # The best-model pass wins when it is at least as clean with a comparable
    # word yield, or when the standard pass is badly garbled and the Sanskrit
    # pass is much cleaner.  Otherwise keep the standard result.
    if (g2 <= g1 and n2 >= words) or (g1 > 0.05 and g2 < 0.6 * g1):
        return t2.strip(), round(c2, 1), n2
    return text, conf, words


def ocr_with_choice(png_bytes: bytes, langs: str) -> tuple[str, float, int, bool]:
    """OCR raw vs preprocessed and keep the better result (confidence x words),
    then refine Devanagari pages with the Sanskrit model.
    Returns (text, confidence, word_count, preprocessed_won)."""
    text, conf, n = _ocr_tsv(png_bytes, langs)
    pre_won = False
    pre = preprocess_png(png_bytes)
    if pre:
        t2, c2, n2 = _ocr_tsv(pre, langs)
        if c2 * max(n2, 1) > conf * max(n, 1):
            text, conf, n, pre_won = t2, c2, n2, True
    text, conf, n = _sanskrit_refine(pre if pre_won else png_bytes, text, conf, n)
    return text, conf, n, pre_won


def _repeated_lines(doc_info: ScopedDoc, min_pages: int = 3) -> set[str]:
    """Lines (watermarks, stamps) printed identically on many scoped pages."""
    from collections import Counter
    counts = Counter()
    for p in doc_info.pages:
        seen = set()
        for line in (p["text"] or "").splitlines() + p["ocr_text"].splitlines():
            norm = " ".join(line.split()).strip()
            if len(norm) > 8:
                seen.add(norm.lower())
        counts.update(seen)
    return {line for line, n in counts.items() if n >= min_pages}


def content_text(doc_info: ScopedDoc) -> str:
    """Scoped text with repeated watermark/stamp lines removed."""
    repeated = _repeated_lines(doc_info)
    chunks = []
    for p in doc_info.pages:
        for line in (p["text"] or "").splitlines() + p["ocr_text"].splitlines():
            norm = " ".join(line.split()).strip()
            if norm and norm.lower() not in repeated:
                chunks.append(norm)
    return "\n".join(chunks)


def is_notice_page(text: str) -> bool:
    """Google Books / HathiTrust / DLI / library-stamp boilerplate: no book metadata."""
    low = text.lower()
    strong = [
        "digital copy", "public domain", "non-commercial", "google-digitized",
        "terms of use", "should be returned", "date due", "library card",
        "borrower", "preserved for generations",
        # Library bookplates / gift stamps ('THE BEQUEST OF E. B. Cowell',
        # 'Presented by ...') carry donor and membership data, never book data
        "bequest of", "presented by", "book card", "accession no",
        "accession number",
        # Series catalogue heading ('BOOKS OF THE ...')
        "books of the",
        # Dedication pages ('This work is dedicated to ...') name honourees
        "work is dedicated",
    ]
    # Garbled dedication header ('WEhis ENT ork is Wevicaten ...' for 'this
    # work is dedicated'): 'is <garbled word ending -icaten>'
    if re.search(r"\bis\s+\w{3,}icaten\b", low):
        return True
    weak = ["copyright", "discoverable", "please do not remove", "removal"]
    if any(m in low for m in strong):
        return True
    # Publisher catalogue pages (series price lists: 'Post 8vo, pp. xii.—72,
    # cloth, price 5s.' / 'out of stock') list OTHER books' metadata
    catalog = ["price rs", "8vo", "cloth", "pp.", "out of stock",
               "in preparation", "in the press", "post 8vo", "net",
               "books of the"]
    if sum(1 for m in catalog if m in low) >= 3:
        return True
    return sum(1 for m in weak if m in low) >= 2


def blank_count(doc_info: ScopedDoc) -> int:
    return sum(1 for p in doc_info.pages if p["blank"])


def count_all_blank_pages(path: str) -> tuple[int, int]:
    """Count blank pages across the WHOLE document (task: 'Blank Pages' must
    reflect every page, not just the scanned scope).  Text pages are skipped
    cheaply; only thin pages get a small render.  Returns (blanks, n_pages)."""
    try:
        doc = pymupdf.open(path)
    except Exception:
        return 0, 0
    blanks, n_pages = 0, doc.page_count
    try:
        if doc.needs_pass and not doc.authenticate(""):
            return 0, n_pages
        for page in doc:
            text = (page.get_text() or "").strip()
            if len(text) >= MIN_TEXT_CHARS:
                continue
            ink = _ink_ratio_grayscale(doc, page)
            if len(text) < 2 and ink < BLANK_INK_RATIO:
                blanks += 1
    except Exception:
        pass
    finally:
        doc.close()
    return blanks, n_pages
