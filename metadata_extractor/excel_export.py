"""Excel export: 'Book Metadata' (all files) + 'Needs Review' (flagged rows)."""

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .pipeline import COLUMNS

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(color="FFFFFF", bold=True)
REVIEW_FILL = PatternFill("solid", fgColor="FCE4D6")


def _autosize(ws, widths=None):
    for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 200)), 1):
        letter = get_column_letter(i)
        if widths and letter in widths:
            ws.column_dimensions[letter].width = widths[letter]
            continue
        longest = 0
        for cell in col:
            v = cell.value
            if v is not None:
                longest = max(longest, len(str(v)))
        ws.column_dimensions[letter].width = min(max(longest + 2, 10), 60)


def export(rows: list[dict], out_path: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "Book Metadata"

    ws.append(COLUMNS)
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in rows:
        ws.append([row.get(c, "") for c in COLUMNS])

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{max(ws.max_row, 1)}"
    _autosize(ws, widths={"A": 34, "E": 34, "H": 30, "X": 40})
    for r in range(2, ws.max_row + 1):
        ws.cell(row=r, column=1).alignment = Alignment(vertical="top", wrap_text=True)

    review_rows = [r for r in rows if r.get("_review")]
    ws2 = wb.create_sheet("Needs Review")
    extra = ["Reason for Review", "Missing Fields", "Confidence"]
    # The pipeline stores the diagnostics under internal keys; map them to
    # the column names the sheet header promises.
    extra_keys = {"Reason for Review": "_reason", "Missing Fields": "_missing",
                  "Confidence": "_confidence"}
    ws2.append(COLUMNS + extra)
    for cell in ws2[1]:
        cell.fill = PatternFill("solid", fgColor="C00000")
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in review_rows:
        ws2.append([row.get(extra_keys.get(c, c), "") for c in COLUMNS + extra])
    ws2.freeze_panes = "A2"
    if ws2.max_row >= 2:
        ws2.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS) + len(extra))}{ws2.max_row}"
    _autosize(ws2, widths={"A": 34, "E": 34, "H": 30, "X": 40,
                           "AA": 45, "AB": 35, "AC": 12})
    for r in range(2, ws2.max_row + 1):
        for c in range(1, len(COLUMNS) + len(extra) + 1):
            ws2.cell(row=r, column=c).fill = REVIEW_FILL

    wb.save(out_path)
    return len(rows), len(review_rows)
