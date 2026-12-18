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

## How extraction works

1. **Scoped scan** (`text_sources.py`): opens each PDF, reads the embedded text
   of the first 5 and last 2 pages, measures rendered ink to detect blank
   pages reliably, and OCRs only pages whose *effective* text (minus repeated
   watermark/stamp lines printed on many pages) is too thin. Tesseract TSV
   output preserves line layout and yields a per-page word confidence.
2. **Filename parsing** (`filename_parser.py`): every file starts with a
   numeric BookID followed by the book name; some files also carry the author
   after it, separated by `%` (`ID%Title%Author`) or a hyphen with an adjacent
   space (`ID Title - Author`, `ID Title- Author`, `ID Title -Author`).
   **BookID and title from the filename are authoritative and are never
   overwritten by text found inside the PDF** (any differing in-book title is
   recorded in Remarks instead).
3. **Field extraction** (`fields.py`):
   - Author precedence: **filename author (trusted) -> catalog slip ->
     inside the PDF**. Inside the PDF the author is looked for in these
     layouts:
     - `<TITLE> / OF / <AUTHOR>` (standalone `OF` line — OCR variants like
       `oF`/`0F` included — or inline, either case: `<TITLE> OF <AUTHOR>`)
     - `<AUTHOR>'S / <TITLE>` (possessive style, standalone or inline)
     - `<TITLE> BY <AUTHOR>` (inline or `BY` on the next line),
       `OR <alternative title>`
     A missing author triggers an **adaptive re-pass at 300 dpi** over the
     first pages (low-confidence scans often reveal the author only then).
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
     postal stamps, and garbled OCR (invalid Devanagari conjunct sequences,
     junk characters) are all rejected.
   - **Notice pages are skipped**: Google Books / HathiTrust / DLI boilerplate
     and library return-slip pages contribute nothing to title or author.
   - Years: CE years 1400-2035, plus Samvat (`-57`) and Shaka (`+78`) conversion.
   - Publisher: imprint lines and prose forms — `… UNIVERSITY PRESS`,
     `MESSRS …`, series lines (`… ORIENTAL SERIES`, `… SANSKRIT SERIES`),
     `printed by … at … Press`, and multi-line `Published under the Authority
     of / on behalf of …` (with OCR-noise tolerance such as `ander` for
     `under`). Royal/government phrases (`His Highness`, `Maharaja`,
     `Government`) are rejected as publishers, never skipped silently.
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
4. **Quality routing** (`pipeline.py`): every row gets a confidence score.
   Missing title/author, unreadable files, low OCR confidence, or poor
   readability send the row to **Needs Review** with a reason and a missing-
   fields list. Readability (Good/Partial/Poor) is computed from
   word-count-weighted OCR confidence.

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
