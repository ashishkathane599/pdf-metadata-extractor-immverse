#!/usr/bin/env python3
"""CLI: extract metadata from PDF folders into an Excel workbook.

Usage:
    python extract_metadata.py <input_folder> [-o output.xlsx] [--langs san+eng]
                               [--dpi 200] [--nas-prefix "//NAS/books"]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metadata_extractor import pipeline
from metadata_extractor.excel_export import export


def main():
    ap = argparse.ArgumentParser(description="PDF metadata extractor (first 5 + last 2 pages)")
    ap.add_argument("input", help="Folder containing PDFs (scanned recursively)")
    ap.add_argument("-o", "--output", default=None, help="Output .xlsx path")
    ap.add_argument("--langs", default="san+eng", help="Tesseract languages, e.g. san+eng, hin, mar")
    ap.add_argument("--dpi", type=int, default=200, help="OCR render DPI")
    ap.add_argument("--nas-prefix", default="", help="Optional NAS URL prefix for the 'NAS link' column")
    ap.add_argument("--tesseract-path", default="", dest="tesseract_path",
                    help="Path to the tesseract executable or its folder (auto-detected on Windows if omitted)")
    ap.add_argument("--tessdata-dir", default="", dest="tessdata_dir",
                    help="Folder containing the high-quality Sanskrit san.traineddata "
                         "(tessdata_best); auto-downloaded on first Devanagari page if omitted")
    ap.add_argument("--neural-ocr", default="off", dest="neural_ocr",
                    choices=["off", "auto", "indra", "mitra", "sansar"],
                    help="Neural OCR engine for Devanagari pages. indra = "
                         "one-code/indra-ocr (fast, ~114 MB, CPU-friendly, "
                         "recommended); mitra = buddhist-nlp/mitra-sanskrit-ocr "
                         "(best Sanskrit quality, needs the surya CLI with a "
                         "vLLM server or llama.cpp GGUF backend); sansar = "
                         "MuseMesh/sansar-ocr-2b (needs torch, ~4.5 GB); "
                         "auto = indra, then mitra, then sansar; off = "
                         "Tesseract only (default)")
    ap.add_argument("--sansar-ocr", action="store_true", dest="sansar_ocr",
                    help="Deprecated alias for --neural-ocr sansar")
    args = ap.parse_args()

    if not os.path.isdir(args.input):
        print(f"error: not a folder: {args.input}", file=sys.stderr)
        sys.exit(2)

    from metadata_extractor import text_sources
    from metadata_extractor import neural_ocr
    if args.sansar_ocr:
        neural_ocr.set_engine("sansar")
    if args.neural_ocr != "off":
        neural_ocr.set_engine(args.neural_ocr)
    if args.tesseract_path:
        text_sources.set_tesseract_path(args.tesseract_path)
    if args.tessdata_dir:
        text_sources.set_tessdata_dir(args.tessdata_dir)
    if not text_sources.tesseract_cmd():
        print("\n" + "=" * 72, flush=True)
        print("WARNING: tesseract.exe was NOT found. Every PDF will be read from", flush=True)
        print("its embedded text layer only — scanned books will yield almost nothing.", flush=True)
        print("Fix: pass --tesseract-path \"C:\\Program Files\\Tesseract-OCR\"", flush=True)
        print("(or the folder holding tesseract.exe), then run again.", flush=True)
        print("=" * 72 + "\n", flush=True)

    out = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.input)) or ".",
        f"book_metadata_{os.path.basename(os.path.normpath(args.input))}.xlsx")
    if os.path.isdir(args.input) and not args.output:
        out = os.path.join(os.path.abspath(args.input), "..",
                           f"{os.path.basename(os.path.normpath(args.input))}_metadata.xlsx")
        out = os.path.normpath(out)

    rows = pipeline.process_folder(args.input, args.langs, args.dpi, args.nas_prefix)
    total, review = export(rows, out)
    print(f"Processed {total} PDFs -> {out}")
    print(f"  Book Metadata: {total} rows")
    print(f"  Needs Review : {review} rows")
    for r in rows:
        if r.get("_review"):
            print(f"    - [{r['Sr. no.']}] {r['Name']}: {r['_reason']} (missing: {r['_missing']})")


if __name__ == "__main__":
    main()
