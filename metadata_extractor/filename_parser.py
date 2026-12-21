"""Filename parsing: recovers BookID, title and author from file names.

Per the collection's conventions:
  - Every file starts with a numeric BookID, then the book name.
  - Some files also carry the author after the book name, separated by '%'
    (e.g. 'ID%Title%Author') or a hyphen with an adjacent space
    (e.g. 'ID Title - Author', 'ID Title- Author', 'ID Title -Author').
  - BookID and title from the filename are authoritative; underscores are
    spacing, never separators.
"""

import os
import re
from urllib.parse import unquote

_ID_PREFIX = re.compile(r"^\s*(\d{1,10})\s*[-_ %]?\s*(.*)$")
_AUTHOR_SPLIT_RE = re.compile(r"\s+[-\u2013]\s*|[-\u2013]\s+|%+")
_NOISE_SUFFIX = re.compile(
    r"\s*[\(\[]?\s*(?:eGangotri|DLI|Digital Library of India|Internet Archive|"
    r"Google Books|IA|GB)\s*[\)\]]?\s*$",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    text = unquote(text)
    text = _NOISE_SUFFIX.sub("", text)
    # '_20' / ' 20' leftovers of URL-encoded spaces ('A_20B', 'A%20B'):
    # dropped before a letter/bracket, but ordinals ('20th') are kept
    text = re.sub(r"(?:(?<=\s)|(?<=_))_?20(?!(?:th|st|nd|rd)\b)(?=\s*[A-Za-z&(])",
                  " ", text)
    return re.sub(r"\s+", " ", text).strip(" -_.%|")


def _looks_like_name(text: str) -> bool:
    t = _clean(text)
    if not t or len(t) < 3 or len(t.split()) > 6:
        return False
    if re.search(r"\d", t):
        return False
    return True


def parse_filename(path: str) -> dict:
    """Return {book_id, title, author, original_name} parsed from a file path."""
    stem = os.path.splitext(os.path.basename(path))[0]
    decoded = unquote(stem)
    book_id, title, author = "", decoded, ""

    match = _ID_PREFIX.match(decoded)
    if match:
        book_id, rest = match.group(1), match.group(2).strip()
        if rest:
            title = rest

    # Author, when the filename carries it: split on the first separator that
    # has an adjacent space (or '%'), keeping titles like 'A-B' intact.
    remainder = title
    parts = _AUTHOR_SPLIT_RE.split(remainder, maxsplit=1)
    if len(parts) == 2 and parts[0].strip():
        candidate = _clean(parts[1])
        if _looks_like_name(candidate):
            title = _clean(parts[0])
            author = candidate

    # Trailing '<title> of <Author>' naming (e.g. 'Anvaya Tippani in Gadadhari
    # of Gadadhar Bhattacharya'); a following 'in ...' names the commented work.
    if not author:
        of_match = re.search(r"\bof\s+([A-Za-z][A-Za-z .]{2,40})$", remainder, re.IGNORECASE)
        if of_match:
            candidate = re.split(
                r"\s+in\s+", of_match.group(1).strip(), maxsplit=1, flags=re.IGNORECASE
            )[0].strip()
            base = _clean(remainder[: of_match.start()])
            if _looks_like_name(candidate) and len(base.split()) >= 2:
                title = base
                author = candidate

    title = _clean(title.replace("_", " "))
    return {
        "book_id": book_id,
        "title": title,
        "author": author,
        "original_name": decoded,
    }
