"""Per-file orchestration: scoped scan -> field extraction -> metadata row."""

import datetime
import os
import re
import time

from . import fields, filename_parser, text_sources, validator

COLUMNS = [
    "Name", "Sr. no.", "Website Link", "BookID", "Name of the Book", "Publisher",
    "Number of Pages", "Name of the Author", "Year of Publishing", "Language",
    "Format", "Book/ Manuscript Digitized By", "Source of the data", "Script",
    "Subject", "State", "Readablity", "Downloaded", "Blank Pages", "File Type",
    "Final Data Extraction", "Q&A Formation", "Training Status", "Remarks",
    "Date", "NAS link",
]


def build_row(path: str, sr_no: int, langs: str, dpi: int, nas_prefix: str = "") -> dict:
    fname = filename_parser.parse_filename(path)
    doc = text_sources.scan_pdf(path, langs=langs, dpi=dpi)
    text = text_sources.full_text(doc)
    slip = fields.parse_slip(text)

    row = {c: "" for c in COLUMNS}
    review, missing, remarks = [], [], []

    row["Name"] = fname["original_name"]
    row["Sr. no."] = sr_no
    row["BookID"] = fname["book_id"] or slip.get("barcode", "")
    row["Number of Pages"] = doc.n_pages if doc.n_pages else ""
    row["Format"] = "PDF"
    row["Date"] = datetime.date.today().isoformat()
    row["Downloaded"] = "Yes"
    row["Q&A Formation"] = "Pending"
    row["Training Status"] = "Pending"

    if doc.error:
        row["File Type"] = "Corrupt PDF" if "password" not in doc.error else "Password-protected PDF"
        row["Final Data Extraction"] = "Failed"
        review.append(f"file unreadable: {doc.error}")
        missing.extend(["Name of the Book", "Name of the Author", "Year of Publishing"])
        row["Remarks"] = "; ".join(review)
        row["_review"] = True
        row["_reason"] = "; ".join(review)
        row["_missing"] = ", ".join(missing)
        return row

    row["File Type"] = "PDF (scanned)" if any(
        p["ocr_text"] and not p["text"] for p in doc.pages) else "PDF"

    # ---------------------------------------------------------------- title
    # BookID and title are taken from the filename and never overwritten by
    # text found inside the PDF.
    title = fields.normalize_title(fname["title"])
    in_book_title = ""
    title_source = "filename" if title else ""

    page_results = []
    for p in doc.pages:
        page_text = p["text"] or p["ocr_text"]
        if not page_text or p["blank"]:
            continue
        if text_sources.is_notice_page(page_text):
            continue
        gate = 60 if fields.DEVANAGARI_RE.search(page_text) else 55
        if p.get("ocr_conf") is not None and p["ocr_conf"] < gate:
            continue
        # Title-page layouts only: long prose pages (essays, prefaces reached
        # by the wider 15-page scope) are never title pages and their headings
        # must not yield authors.
        if len(page_text) > 800:
            continue
        res = fields.extract_title_author_from_page(page_text)
        res["_conf"] = p["ocr_conf"]
        res["_page"] = p["number"]
        page_results.append(res)

    page_title, page_title_score, page_title_res = "", -1, None
    for res in page_results:
        cand = fields.normalize_title(res["title"])
        if not cand:
            continue
        score = len(cand)
        if res["author"] or res["editor"] or res["translator"] or res["alt_title"]:
            score += 40
        if res["_conf"] is not None:
            score += res["_conf"]
        if score > page_title_score:
            page_title, page_title_score, page_title_res = cand, score, res

    if not title:
        if slip.get("title"):
            title = fields.normalize_title(slip["title"])
            title_source = "slip"
        elif page_title and len(page_title) >= 4:
            title = page_title
            title_source = "title page"
    elif page_title and fields._clean_line(page_title).lower() != fields._clean_line(title).lower():
        res = page_title_res
        completed = fields.fuller_title(title, page_title) if res is not None else ""
        if completed:
            # Task 2: the filename title is sometimes a truncated form of the
            # title printed in the book; keep the validated fuller form.
            title = completed
            remarks.append(f"Title completed from book: {completed}")
        elif res is not None and (res["author"] or res["editor"]
                                  or res["translator"] or res["alt_title"]):
            remarks.append(f"Title in book: {page_title}")

    # --------------------------------------------------------------- author
    # Priority: filename author (trusted) -> catalog slip -> inside the PDF.
    # A missing author is left blank, never fabricated and never flagged.
    author = (fields.normalize_author_phrase(fields._clean_line(fname["author"]))
              if fname["author"] else "")
    author_conf = 90 if author else 0
    def _is_contributor(name: str) -> bool:
        """Task 1 (red/orange): a slip or page 'author' that the book itself
        presents as editor/translator is a contributor, never the author."""
        if not name:
            return False
        key = fields._clean_line(name).strip(" .,").lower()
        for res in page_results:
            for contrib in [res.get("editor", ""), res.get("translator", ""),
                            *res.get("contributors", [])]:
                if contrib and key == fields._clean_line(contrib).strip(" .,").lower():
                    return True
        return False

    fname_author = author
    if not author and slip.get("author"):
        cand = fields.normalize_author_phrase(fields._clean_line(slip["author"]))
        if cand and fields.is_plausible_author(cand):
            if _is_contributor(cand):
                remarks.append(f"slip name '{cand}' appears in the book as editor/translator; author left blank")
            else:
                author, author_conf = cand, 70

    # In-book author: the first clean title-page hit wins (title pages
    # precede mid-book by-lines reached by the wider 15-page scope).
    book_author = ""
    for res in page_results:
        cand = fields.normalize_author_phrase(fields._clean_line(res["author"]).strip(" .,"))
        if cand and fields.is_plausible_author(cand) and fields.author_confidence(cand) >= 60:
            book_author = cand
            break

    if fname_author and book_author:
        # Cross-check filename vs book: when both names agree (high
        # similarity), the OCR'd in-book form is the verified author; when
        # they disagree, the filename form is trusted and the book hit is
        # treated as noise.
        ratio = fields.name_similarity(fname_author, book_author)
        if ratio >= 0.55:
            author = book_author
            if fields._clean_line(book_author).lower() != fields._clean_line(fname_author).lower():
                remarks.append(
                    f"author cross-checked with book: filename '{fname_author}' ~ book '{book_author}'")
        else:
            remarks.append(
                f"book shows '{book_author}' but filename says '{fname_author}'; kept filename author")
    elif not author and book_author:
        author, author_conf = book_author, fields.author_confidence(book_author)

    # ---------------------------------------------------------------- rest
    # Publisher/year live on imprint pages: mine the first 5 pages first
    # (their text is the pre-15-page-scope signal), then deeper scoped pages
    # in order, trusting only cleanly-OCR'd ones — ad pages and prose
    # mentions of 'Press' deeper in the book must not win.
    front_numbers = {p["number"] for p in doc.pages[:5]}
    front_text = "\n".join(
        chunk for p in doc.pages[:5]
        for chunk in [p["text"], p["ocr_text"]] if chunk
    )
    publisher = fields.extract_publisher(front_text)
    year, year_note = fields.extract_year(front_text)
    for p in doc.pages[5:]:
        if publisher and year:
            break
        ptext = "\n".join(chunk for chunk in [p["text"], p["ocr_text"]] if chunk)
        if not ptext.strip() or text_sources.is_notice_page(ptext):
            continue
        # Skip long prose pages: introductions mention years and presses
        # historically ('discovered in 1880'), never as imprint data.
        if len(ptext) > 800:
            continue
        if p.get("ocr_conf") is not None and p["ocr_conf"] < 70:
            continue
        if not publisher:
            publisher = fields.extract_publisher(ptext)
        if not year:
            year, year_note2 = fields.extract_year(ptext)
            year_note = year_note or year_note2
    signal_text = text_sources.content_text(doc)
    script, language = fields.detect_script_and_language(signal_text, slip.get("language", ""))

    # Adaptive re-pass: when key fields are still missing, re-OCR the first
    # pages at 300 dpi with a relaxed gate and merge the result — small or
    # degraded fonts often surface the data only on this pass.
    retry_pages = []
    if (not author or not language or not publisher or not year) and doc.n_pages and not doc.error:
        for page_number in range(min(5, doc.n_pages)):
            retry_text, retry_conf, _ = text_sources.ocr_page_at(
                path, page_number, dpi=max(dpi, 300), langs=langs)
            if retry_text:
                retry_pages.append((retry_text, retry_conf))
        merged = text + "\n" + "\n".join(
            t for t, _ in retry_pages if not text_sources.is_notice_page(t))
        publisher = publisher or fields.extract_publisher(merged)
        if not year:
            year, year_note2 = fields.extract_year(merged)
            year_note = year_note or year_note2
        if not language:
            for retry_text, _ in retry_pages:
                if text_sources.is_notice_page(retry_text) or len(retry_text) < 40:
                    continue
                r_script, r_language = fields.detect_script_and_language(retry_text)
                if r_language:
                    script, language = r_script, r_language
                    break
        if not author:
            for retry_text, retry_conf in retry_pages:
                if text_sources.is_notice_page(retry_text):
                    continue
                gate = 60 if fields.DEVANAGARI_RE.search(retry_text) else 50
                if retry_conf < gate:
                    continue
                res = fields.extract_title_author_from_page(retry_text)
                cand = fields._clean_line(res["author"]).strip(" .,")
                if cand and fields.is_plausible_author(cand):
                    author = cand
                    author_conf = max(author_conf, fields.author_confidence(cand) - 10)
                    remarks.append("author recovered via 300-dpi OCR re-pass")
                    break

    # Pages 6-10: some books carry 2-3 leading blank/notice pages, so the real
    # title page sits just outside the 5-page head; OCR it before giving up.
    # The higher-quality text also feeds publisher/year recovery.
    if (not author or not publisher or not year) and doc.n_pages and not doc.error and doc.n_pages > 5:
        retry_pages_2 = []
        for page_number in range(5, min(10, doc.n_pages)):
            retry_text, retry_conf, _ = text_sources.ocr_page_at(
                path, page_number, dpi=max(dpi, 300), langs=langs)
            if not retry_text or text_sources.is_notice_page(retry_text):
                continue
            retry_pages_2.append((retry_text, retry_conf))
        if not author:
            for pn, (retry_text, retry_conf) in enumerate(retry_pages_2):
                gate = 60 if fields.DEVANAGARI_RE.search(retry_text) else 45
                if retry_conf < gate:
                    continue
                res = fields.extract_title_author_from_page(retry_text)
                cand = fields.normalize_author_phrase(fields._clean_line(res["author"]).strip(" .,"))
                if cand and fields.is_plausible_author(cand):
                    author = cand
                    author_conf = max(author_conf, fields.author_confidence(cand) - 10)
                    remarks.append(f"author recovered from page {pn + 6} (extended OCR)")
                    break
        if not publisher or not year:
            merged2 = text + "\n" + "\n".join(t for t, _ in retry_pages_2
                                              if not text_sources.is_notice_page(t))
            if not publisher:
                publisher = publisher or fields.extract_publisher(merged2)
            if not year:
                year, year_note2 = fields.extract_year(merged2)
                year_note = year_note or year_note2

    for res in page_results:
        if res["editor"]:
            remarks.append(f"Editor: {res['editor']}")
        if res["translator"]:
            remarks.append(f"Translator: {res['translator']}")
        if res["alt_title"]:
            remarks.append(f"Alt title: {res['alt_title']}")

    # Language/Script/State are never left blank; when nothing readable was
    # extracted they are marked Unknown instead of empty cells.
    if not language:
        language = "Unknown"
    if not script:
        script = "Unknown"
    source = fields.detect_source(text)
    state = (fields.detect_state(text) or fields.detect_state(publisher))
    if not state and source in ("eGangotri", "Dharmartha Trust J&K"):
        state = "Jammu & Kashmir"
    if not state:
        state = "Unknown"
    if text_sources.langs_warning():
        remarks.append(text_sources.langs_warning())
    blanks, n_all = text_sources.count_all_blank_pages(path)
    scanned = len(doc.pages)
    weighted = [(p["ocr_conf"], p.get("ocr_words", 0)) for p in doc.pages
                if p["ocr_conf"] is not None and p.get("ocr_words", 0) >= 8]
    if weighted:
        total_words = sum(n for _, n in weighted)
        mean_conf = sum(c * n for c, n in weighted) / total_words if total_words else None
    else:
        mean_conf = None

    row["Name of the Book"] = title
    row["Name of the Author"] = author
    row["Publisher"] = publisher
    row["Year of Publishing"] = year
    row["Language"] = language
    row["Script"] = script
    row["Subject"] = fields.normalize_title(slip["subject"]) if slip.get("subject") else ""
    url_match = re.search(r"https?://\S*(?:archive\.org|dli)\S*", text, re.IGNORECASE)
    if url_match:
        row["Website Link"] = url_match.group(0).rstrip(".,;)")
    row["Book/ Manuscript Digitized By"] = source if source in (
        "eGangotri", "Dharmartha Trust J&K") else ""
    row["Source of the data"] = source
    row["State"] = state
    row["Blank Pages"] = f"{blanks} of {n_all}"
    if year_note:
        remarks.append(year_note)
    if slip.get("pages") and doc.n_pages:
        try:
            if abs(int(slip["pages"]) - doc.n_pages) <= 2:
                remarks.append("page count matches catalog slip")
        except ValueError:
            pass

    # ---------------------------------------------------------- readability
    has_text_layer = any(len(p["text"]) >= text_sources.MIN_TEXT_CHARS
                         for p in doc.pages)
    if mean_conf is None:
        readability = "Good" if has_text_layer else "Partial"
    elif mean_conf >= 75:
        readability = "Good"
    elif mean_conf >= 50:
        readability = "Partial"
    else:
        readability = "Poor"
    row["Readablity"] = readability

    # --------------------------------------------------------------- review
    if not title:
        missing.append("Name of the Book")
        review.append("title not found")
    if not year:
        missing.append("Year of Publishing")
    if not language:
        missing.append("Language")
    if readability == "Poor":
        review.append("OCR quality poor")
    if doc.encrypted:
        review.append("opened with empty password")

    row["Final Data Extraction"] = "Done" if title else "Partial"
    row["Remarks"] = "; ".join(remarks)

    confidence = 100
    if not title:
        confidence -= 30
    if not author:
        confidence -= 10
    if not year:
        confidence -= 10
    if not language:
        confidence -= 10
    if readability == "Poor":
        confidence -= 15
    elif readability == "Partial":
        confidence -= 5
    row["_confidence"] = confidence
    row["_review"] = bool(review) or confidence < 60
    row["_reason"] = "; ".join(review) if review else "low confidence"
    row["_missing"] = ", ".join(dict.fromkeys(missing))
    fixes = validator.validate_and_clean(row)
    if fixes:
        row["Remarks"] = "; ".join([r for r in [row.get("Remarks", ""), *fixes] if r])
        row["_reason"] = "; ".join([r for r in [row.get("_reason", ""), *fixes] if r])
        row["_review"] = True
    # No data found in the book: write '-' instead of an empty cell.
    for col in ("Name of the Author", "Publisher", "Year of Publishing"):
        if not row.get(col):
            row[col] = "-"
    if nas_prefix:
        row["NAS link"] = nas_prefix.rstrip("/") + "/" + os.path.relpath(path)
    return row


def process_folder(root: str, langs: str, dpi: int, nas_prefix: str = "") -> list[dict]:
    pdfs = []
    for dirpath, _dirs, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(".pdf"):
                pdfs.append(os.path.join(dirpath, f))
    pdfs.sort()
    rows = []
    total = len(pdfs)
    for i, path in enumerate(pdfs, 1):
        name = os.path.basename(path)
        print(f"[{i}/{total}] Processing {name} ...", flush=True)
        start = time.time()
        try:
            rows.append(build_row(path, i, langs, dpi, nas_prefix))
        except Exception as exc:
            print(f"[{i}/{total}] FAILED  {name}: {exc}", flush=True)
            row = {c: "" for c in COLUMNS}
            row.update({
                "Name": os.path.splitext(os.path.basename(path))[0],
                "Sr. no.": i, "Format": "PDF", "File Type": "Corrupt PDF",
                "Final Data Extraction": "Failed", "Date": datetime.date.today().isoformat(),
                "Remarks": f"unexpected error: {exc.__class__.__name__}",
                "_review": True, "_reason": f"unexpected error: {exc}",
                "_missing": "all fields",
            })
            rows.append(row)
        else:
            row = rows[-1]
            elapsed = time.time() - start
            print(
                f"[{i}/{total}] Done     {name} ({elapsed:.1f}s) | "
                f"author: {row.get('Name of the Author') or '-'} | "
                f"publisher: {row.get('Publisher') or '-'} | "
                f"year: {row.get('Year of Publishing') or '-'}",
                flush=True,
            )
    return rows
