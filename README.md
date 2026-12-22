# PDF Book-Metadata Extraction System

Extracts structured metadata from collections of PDF files (books and
manuscripts) by scanning **only the first 5 pages and the last 2 pages** of
each PDF, and exports the results into an Excel workbook with two sheets:
**Book Metadata** (every file) and **Needs Review** (rows a human should check).

Handles printed/digital-text PDFs, scanned PDFs, hybrid PDFs, and manuscripts
(including catalog-slip manuscripts and handwritten/unlabeled ones), across
Sanskrit, Hindi, Marathi and English in Devanagari, Latin transliteration with
ISO 15919 diacritics (Ā, Ī, Ū, Ṛ, Ṝ, Ḷ, Ḹ, Ṅ, Ñ, Ṭ, Ḍ, Ṇ, Ś, Ṣ, Ḥ), and other
Indic scripts. Corrupted, empty and password-protected files are detected and
routed to Needs Review instead of crashing the run.

## Requirements

- Python 3.10+
- Tesseract OCR with the languages you need:
  ```bash
  sudo apt-get install tesseract-ocr tesseract-ocr-san tesseract-ocr-hin tesseract-ocr-mar
  ```
- **Windows**: install the [UB-Mannheim tesseract build](https://github.com/UB-Mannheim/tesseract/wiki)
  and select **Sanskrit (san)**, **Hindi (hin)**, **Marathi (mar)** language
  data in the installer. The system auto-detects
  `C:\Program Files\Tesseract-OCR\tesseract.exe` (and `%LOCALAPPDATA%\Programs\Tesseract-OCR`)
  even when tesseract is not on PATH; otherwise pass it explicitly:
  ```
  python extract_metadata.py <folder> --tesseract-path "C:\Program Files\Tesseract-OCR"
  ```
  If OCR is unavailable, every row's Remarks column says so and
  Language/Script/State fall back to `Unknown`.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python extract_metadata.py <folder-with-pdfs> [-o output.xlsx] [--langs san+eng] [--dpi 200] [--nas-prefix "//NAS/books"]
```

- `<folder-with-pdfs>` is scanned recursively; every `*.pdf` becomes one row.
- `--langs` is passed to Tesseract (default `san+eng`; add `hin`, `mar`, ...).
- `--nas-prefix` fills the `NAS link` column with the file's path under your
  NAS mount prefix.
- Output defaults to `<folder>_metadata.xlsx` next to the folder.

Example:

```bash
python extract_metadata.py /data/eGangotri/sanskrit -o metadata.xlsx --langs san+eng --nas-prefix "//NAS/eGangotri"
```

### Optional: neural OCR for Devanagari pages (--neural-ocr)

Tesseract's Sanskrit reading is the weak link on old scans. Three neural
engines can replace it on Devanagari pages only (Latin pages and all
layout/pattern logic stay unchanged); each falls back to the next, and to
Tesseract, when unavailable:

| engine | model | size | speed (CPU) | quality |
|---|---|---|---|---|
| `indra` | [one-code/indra-ocr](https://huggingface.co/one-code/indra-ocr) | ~114 MB, no PyTorch | ~1 s/page | good general Devanagari (not Sanskrit-tuned) |
| `mitra` | [buddhist-nlp/mitra-sanskrit-ocr](https://huggingface.co/buddhist-nlp/mitra-sanskrit-ocr) | ~1.6 GB | minutes/page on CPU (llama.cpp), fast on GPU (vLLM) | best Sanskrit accuracy (~1.7% letter error) |
| `sansar` | [MuseMesh/sansar-ocr-2b](https://huggingface.co/MuseMesh/sansar-ocr-2b) | ~4.5 GB | minutes/page on CPU, seconds on GPU | excellent, general Indic |

```bash
# recommended: fast, small, CPU-friendly
pip install indra-ocr
python extract_metadata.py <folder> -o metadata.xlsx --neural-ocr indra

# best Sanskrit quality (GPU: serve with vLLM first)
vllm serve buddhist-nlp/mitra-sanskrit-ocr --served-model-name datalab-to/surya-ocr-2 --trust-remote-code
SURYA_INFERENCE_BACKEND=vllm SURYA_INFERENCE_URL=http://localhost:8000/v1 \
  python extract_metadata.py <folder> -o metadata.xlsx --neural-ocr mitra

# best Sanskrit quality on a CPU/Mac (llama.cpp GGUF build)
pip install "surya-ocr==0.22.1"
export SURYA_GGUF_REPO=buddhist-nlp/mitra-sanskrit-ocr-gguf
export SURYA_GGUF_MODEL_FILE=mitra-sanskrit-ocr.gguf
export SURYA_GGUF_MMPROJ_FILE=mitra-sanskrit-mmproj.gguf
export LLAMA_CPP_EXTRA_ARGS="--image-max-tokens 6144"
python extract_metadata.py <folder> -o metadata.xlsx --neural-ocr mitra

# auto = indra, then mitra, then sansar (first that loads wins)
python extract_metadata.py <folder> -o metadata.xlsx --neural-ocr auto

# legacy flag, same as --neural-ocr sansar
python extract_metadata.py <folder> -o metadata.xlsx --sansar-ocr
```

- Engines download their models on first use and cache them.
- When an engine or its dependencies are missing, the run silently
  continues with Tesseract (plus the tessdata_best Sanskrit second pass).
- The neural reading replaces Tesseract's only when it is cleaner
  (garble-scored), so a bad neural page never degrades a good result.

## How extraction works

1. **Scoped scan** (`text_sources.py`): opens each PDF, reads the embedded text
   of the **first 15 and last 2 pages** (blank gaps between front-matter pages
   often hide the title page and imprint), measures rendered ink to detect
   blank pages reliably, and OCRs only pages whose *effective* text (minus
   repeated watermark/stamp lines printed on many pages) is too thin.
   Tesseract TSV line grouping preserves title-page layout and yields a
   per-page word confidence. **Pages whose OCR text contains Devanagari get a
   second pass with the high-quality Sanskrit model** (tessdata_best
   `san.traineddata`, auto-downloaded to `tessdata_best/` next to the script
   on first use, or point `--tessdata-dir` / the `TESSDATA_BEST` env var at an
   existing copy); the cleaner of the two results is kept, and the feature
   silently falls back to the standard model when the file is unavailable.
2. **Filename parsing** (`filename_parser.py`): every file starts with a
   numeric BookID followed by the book name; some files also carry the author
   after it, separated by `%` (`ID%Title%Author`) or a hyphen with an adjacent
   space (`ID Title - Author`, `ID Title- Author`, `ID Title -Author`).
   **BookID always comes from the filename.** For the title, the in-book form
   (catalog-slip title first, then the title page) is compared with the
   filename transliteration: when the two are **similar** (≥ 0.6 after
   normalising case/punctuation), the **filename form wins** — it is the
   cleaner of the two — and the in-book wording is preserved in Remarks as
   `Title in book: …`. When they differ materially (e.g. a Devanagari
   in-book title vs a Latin filename), the in-book title is kept and the
   filename form is recorded as `Title from filename: …`. Filename-titled
   fallback also applies when nothing readable is found inside the PDF, and
   URL-encoded space artifacts (`_20` / `%20`) in filenames are cleaned.
   Junk that only looks like a title — page headings (`CONTENTS`, `PREFACE`),
   institutions (`Asiatic Society…`, `High Court…`, `Private Limited…`,
   `Ramakrishna Mission`), Devanagari prose with Latin OCR tails, or a Latin
   period glued inside Devanagari — is rejected, falling back to the
   filename title.
3. **Field extraction** (`fields.py`):
   - Author precedence: **catalog slip -> filename author <-> in-book
     cross-check -> inside the PDF**. The slip is the book's own catalog data
     (often Devanagari, e.g. `महादेवः` for filename `Mahadeva`). When the
     filename carries an author AND the book yields one, the two are compared
     (`name_similarity`, tolerant of OCR garble and word order): if they agree
     (ratio >= 0.55) the OCR'd in-book form is used; if they disagree the
     filename form is kept and the book hit is noted in Remarks. Inside the
     PDF the author is looked for in these layouts:
     - `<TITLE> / OF / <AUTHOR>` (standalone `OF` line — OCR variants like
       `oF`/`0F` included — or inline, either case: `<TITLE> OF <AUTHOR>`),
       half-title lines beginning with lowercase `of <AUTHOR>`
     - `<AUTHOR>'S / <TITLE>` (possessive style, standalone or inline)
     - `<TITLE> BY <AUTHOR>` (inline or `BY` on the next line),
       `OR <alternative title>`
     - Devanagari author markers on title pages: `<नाम>कृत`,
       `<नाम>विरचित`, `<नाम>प्रणीत` (e.g. `श्रीविज्ञानेश्वरकृतमिताक्षरा`)
     Names the book itself presents as editor/translator are excluded from the
     in-book author (but a catalog-slip author is trusted). Initials and
     credentials after a name are cleaned (`Bhartrhari, M. B.` ->
     `Bhartrhari`, `…, M.A` stripped), dedication phrases
     (`RESPECT AND ADMIRATION`), prose continuations (`…, and the still …`)
     and library-catalog inverted names (`JUDGE, H. M`) are rejected.
     A missing author triggers an **adaptive re-pass at 300 dpi** over the
     first pages, then over **pages 6-10** (books whose title page sits behind
     2-3 leading blank/notice pages), (low-confidence scans often reveal the
     author only then).
     That re-pass uses **OpenCV image cleanup** (denoise, adaptive
     binarisation, deskew) when `opencv-python-headless` is installed, keeping
     whichever OCR result — raw or cleaned — scores better.
     **If no author is found anywhere, the field is left blank** — never
     fabricated, never flagged as an error.
   - Filenames may also name the author as a trailing
     `<title> of <Author>` (e.g. `Anvaya Tippani in Gadadhari of Gadadhar
     Bhattacharya`), which is picked up by the filename parser.
   - Catalog slips: `Title - X`, `Author - Y`, `Subject - Z`, `Creator - C`,
     `Language - L`, `Pages - N`, `Publication Year - Y`, `Barcode : N`.
   - **Devanagari prose lines, danda-marked text and shelf-marks are rejected
     as titles**; title-page candidates are scored by length, author-page
     context and OCR confidence.
   - **Role lines are never authors**: `EDITED BY`, `TRANSLATED BY`,
     `COMMENTATOR`, prefaces, etc. are recorded in Remarks (fuzzy-matched, so
     OCR garble like `MDITED BY` still counts). A found editor/translator is
     never written into `Name of the Author`.
   - **Noise filters for author candidates**: `THE EDITOR`, `His Highness`,
     `Folios 2`, place fragments (`Bengal`, `Madras for`), credential lines
     (`Professor of Sanskrit`, `Assistant Librarian`), imprint fragments
     (`Gopal Mandir, Benares`), prose sentences, shelf-marks, barcodes,
     catalog category labels (`Tantra Literature`, `… Collection`,
     `… MSS Library`), descriptive tails (`…, a descendant of the author`),
     `MSS …` catalog prefixes, and garbled OCR (invalid Devanagari conjunct
     sequences, junk characters) are all rejected. Descriptive author values
     are repaired where safe: `X is an epitome of Y` -> `X`;
     `X, connected with Y` -> `Y`.
   - **Notice pages are skipped**: Google Books / HathiTrust / DLI boilerplate
     and library return-slip pages contribute nothing to title or author.
   - Years: CE years 1400-2035; Devanagari era statements are **kept as
     printed** (`शके १८२६, संवत् १९६१`, `१९९७ विक्रमी`) instead of being
     converted, with OCR-noise filtering; Latin `Samvat 1826` / `S. 1826` /
     `Shaka …` forms are still converted to CE (`-57` / `+78`).
   - Publisher: imprint lines and prose forms — institutional publishers
     (`Asiatic Society of Bengal`, `Oriental Institute, Baroda`),
     firm names (`GOPAL NARAYAN & Co.` after a `BOMBAY:` line),
     `… UNIVERSITY PRESS`, `MESSRS …`, series lines (`… ORIENTAL SERIES`,
     `… SANSKRIT SERIES`), `printed by … at … Press`,
     `Printed at the "X" Steam Press`, `at the X Press`, multi-line
     `Published under the Authority of / on behalf of …` (checked before the
     press-name patterns, with OCR-noise tolerance such as `ander` for
     `under`; the captured institution — e.g. `Government of Travancore` —
     is kept, not its press), **Devanagari imprints** (`… यन्त्रालये …
     प्रकाशिता`, `मुद्रित`, `पता:- खेमराज श्रीकृष्णदास` — strictly gated
     against OCR garble, Latin leakage and junk characters), and
     catalog-slip headers (`Shri Raghunatha Temple MSS. Library, JAMMU`).
     Leading `BY` / `Published by` prefixes are stripped from captured
     values. Royal patronage phrases (`His Highness`, `Maharaja`) are
     rejected as publishers, never skipped silently.
   - Script and language: Unicode-range detection (Devanagari, Bengali,
     Gujarati, Kannada, Tamil, Telugu, Malayalam, Oriya, Arabic, Latin) with
     marker-word scoring to separate Sanskrit / Hindi / Marathi, and diacritic
     detection for transliterated Sanskrit.
   - **Language, Script and State are never left blank**: they are detected
     from the scoped text, re-detected on the 300-dpi re-pass when the first
     pass was too poor, and `Unknown` is written only when a PDF has no
     readable text at all. State falls back: city in text -> publisher city ->
     digitizer source (eGangotri / Dharmartha -> Jammu & Kashmir) -> `Unknown`.
   - **Missing tesseract language packs no longer fail silently**: the system
     checks installed languages, falls back to what is available and records
     the warning in Remarks.
   - Source/digitizer detection: eGangotri, Dharmartha Trust J&K, Digital
     Library of India, Internet Archive, Google Books, Shri Raghunatha Temple
     MSS Library; state inferred from imprint cities.
7. **Quality routing** (`pipeline.py`): every row gets a confidence score.
   Missing title/author, unreadable files, low OCR confidence, or poor
   readability send the row to **Needs Review** with a reason and a missing-
   fields list. Readability (Good/Partial/Poor) is computed from
   word-count-weighted OCR confidence.

4. **Field validation** (`validator.py`): every row is validated just before
   export — author candidates are re-normalised (initials like `M.M. Ruchi
   Datta` accepted) and rejected if implausible,
   equal to the title, or role text; publishers and years are sanity-checked;
   Language/Script/State can never end up blank. Failures blank the cell and
   record the reason in Remarks, so no messy or wrong data enters the sheet.
   Fields with no data found in the book are written as `-` instead of empty
   cells (Author, Publisher, Year of Publishing).
5. **Blank Pages** (`text_sources.count_all_blank_pages`): counts blank pages
   across the **whole document** (not just the scanned scope), reported as
   `<blanks> of <total pages>`. Text-layer pages are checked cheaply; only
   thin pages get a small 50-dpi render, so even 500+ page scanned books stay
   fast.
6. **Real-time progress** (`pipeline.process_folder`): the terminal prints
   `[i/N] Processing <file> ...` before each PDF and
   `[i/N] Done <file> (elapsed) | author: … | publisher: … | year: …`
   (or `FAILED …`) immediately after it finishes.

## Excel output

- **Book Metadata**: one row per PDF with all target columns — Name, Sr. no.,
  Website Link, BookID, Name of the Book, Publisher, Number of Pages, Name of
  the Author, Year of Publishing, Language, Format, Book/ Manuscript Digitized
  By, Source of the data, Script, Subject, State, Readablity, Downloaded,
  Blank Pages, File Type, Final Data Extraction, Q&A Formation, Training
  Status, Remarks, Date, NAS link. Frozen header, autofilter.
- **Needs Review**: the flagged subset plus `Reason for Review`,
  `Missing Fields` and `Confidence` columns, highlighted for quick triage.

## Repository layout

```
extract_metadata.py            CLI entry point
metadata_extractor/
  text_sources.py              scoped scanning, OCR, blank detection
  filename_parser.py           filename -> BookID / title / author hints
  fields.py                    title/author heuristics and noise filters
  pipeline.py                  per-file orchestration, row building
  excel_export.py              Excel workbook writer
sample_pdfs/                   six sample PDFs used for testing
book_metadata.xlsx             output produced from the sample PDFs
```

## Notes

- OCR runs only where needed (at most 7 pages per PDF), keeping runs fast even
  for large collections.
- `Subject` is left blank unless a trusted source provides it; OCR-garbled
  subject text is deliberately not propagated.
- Workflow columns (`Q&A Formation`, `Training Status`, `Website Link`,
  `NAS link`) are pre-filled where possible (`Pending` / path mapping) and left
  for the team otherwise.
