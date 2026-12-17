"""PDF metadata extraction system.

Scans only the first 5 and last 2 pages of every PDF in a folder tree,
extracts structured book metadata (digital text layer or OCR), and writes
an Excel workbook with "Book Metadata" and "Needs Review" sheets.
"""

__version__ = "1.0.0"
