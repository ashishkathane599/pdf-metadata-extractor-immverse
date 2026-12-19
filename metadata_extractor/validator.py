"""Final field validation: no messy or wrong data may enter the Excel sheet.

Every row passes through validate_and_clean() just before export.  The checks
are deliberately conservative: values that fail are blanked (and noted in
Remarks) rather than repaired with guesses — a missing value is acceptable, a
wrong value is not.
"""

import re

from . import fields


def _clean_cell(val) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def _validate_author(row: dict, fixes: list[str]):
    author = _clean_cell(row.get("Name of the Author"))
    title = _clean_cell(row.get("Name of the Book"))
    if not author:
        return
    cleaned = fields.normalize_author_phrase(author)
    if cleaned != author:
        if cleaned:
            fixes.append(f"author cleaned: '{author}' -> '{cleaned}'")
        else:
            fixes.append(f"author removed (noise): '{author}'")
        author = cleaned
    if not author:
        row["Name of the Author"] = ""
        return
    if not fields.is_plausible_author(author):
        fixes.append(f"author removed (implausible): '{author}'")
        row["Name of the Author"] = ""
        return
    if title and author.strip(" .,").lower() == title.strip(" .,").lower():
        fixes.append(f"author removed (same as title): '{author}'")
        row["Name of the Author"] = ""
        return
    if re.search(r"\b(?:EDITED BY|TRANSLATED BY|EDITOR|TRANSLATOR)\b", author, re.IGNORECASE):
        fixes.append(f"author removed (role text): '{author}'")
        row["Name of the Author"] = ""
        return
    row["Name of the Author"] = author.strip(" .,;:-")


def _validate_publisher(row: dict, fixes: list[str]):
    publisher = _clean_cell(row.get("Publisher"))
    if not publisher:
        return
    if not fields._valid_publisher(publisher) or fields.garble_score(publisher) > 0.15:
        fixes.append(f"publisher removed (implausible): '{publisher}'")
        row["Publisher"] = ""
        return
    row["Publisher"] = publisher


def _validate_year(row: dict, fixes: list[str]):
    year = _clean_cell(row.get("Year of Publishing"))
    if not year:
        return
    # Era statements kept as printed ('शके १८२६, संवत् १९६१', '१९९७ विक्रमी')
    if fields.DEVANAGARI_RE.search(year) or re.search(r"[०-९]", year):
        if not re.search(r"[०-९\d]", year):
            fixes.append(f"year removed (no digits): '{year}'")
            row["Year of Publishing"] = ""
        return
    if not re.fullmatch(r"\d{4}", year) or not (1400 <= int(year) <= 2035):
        fixes.append(f"year removed (out of range): '{year}'")
        row["Year of Publishing"] = ""


def _validate_core_fields(row: dict, fixes: list[str]):
    if not _clean_cell(row.get("Language")):
        row["Language"] = "Unknown"
    if not _clean_cell(row.get("Script")):
        row["Script"] = "Unknown"
    if not _clean_cell(row.get("State")):
        row["State"] = "Unknown"
    pages = _clean_cell(row.get("Number of Pages"))
    if pages and not re.fullmatch(r"\d+", pages):
        digits = re.search(r"\d+", pages)
        row["Number of Pages"] = digits.group(0) if digits else ""


def validate_and_clean(row: dict) -> list[str]:
    """Validate + clean one metadata row in place.  Returns fix descriptions."""
    fixes: list[str] = []
    for col in ("Name", "Name of the Book", "Publisher", "Name of the Author",
                "Language", "Script", "State", "Subject", "Source of the data",
                "Book/ Manuscript Digitized By"):
        row[col] = _clean_cell(row.get(col))
    _validate_author(row, fixes)
    _validate_publisher(row, fixes)
    _validate_year(row, fixes)
    _validate_core_fields(row, fixes)
    return fixes
