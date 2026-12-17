"""Filename parsing: recovers BookID, title and author hints from file names.

Supported shapes (after URL-decoding, e.g. %20 -> space):
    12345%Title%Author          (percent-separated triples)
    12345 - Title - Author      (dash-separated triples)
    12345_Title                 (underscore-separated)
    12345 Title                 (bare ID + title)
A trailing extension and collection markers are stripped from titles.
"""

import os
import re
from urllib.parse import unquote

_ID_PREFIX = re.compile(r"^\s*(\d{1,10})\s*(?:[-_ %]|$)\s*(.*)$")
_NOISE_SUFFIX = re.compile(
    r"\s*[\(\[]?\s*(?:eGangotri|DLI|Digital Library of India|Internet Archive|"
    r"Google Books|IA|GB)\s*[\)\]]?\s*$",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    text = unquote(text)
    text = _NOISE_SUFFIX.sub("", text)
    text = re.sub(r"\s+", " ", text).strip(" -_.%|")
    return text


def parse_filename(path: str) -> dict:
    """Return {book_id, title, author, original_name} parsed from a file path."""
    stem = os.path.splitext(os.path.basename(path))[0]
    decoded = unquote(stem)
    book_id, title, author = "", "", ""

    if "%" in decoded:
        parts = [_clean(p) for p in decoded.split("%") if _clean(p)]
        if parts and parts[0].isdigit():
            book_id = parts[0]
            if len(parts) > 1:
                title = parts[1]
            if len(parts) > 2:
                author = parts[2]
    elif " - " in decoded:
        parts = [_clean(p) for p in decoded.split(" - ")]
        if parts and parts[0].isdigit():
            book_id = parts[0]
            if len(parts) > 1:
                title = parts[1]
            if len(parts) > 2:
                author = " - ".join(parts[2:])
    else:
        match = _ID_PREFIX.match(decoded)
        if match:
            book_id, rest = match.group(1), match.group(2)
            title = _clean(rest.replace("_", " "))
        else:
            title = _clean(decoded.replace("_", " "))

    return {
        "book_id": book_id,
        "title": title,
        "author": author,
        "original_name": decoded,
    }
