"""Field extraction heuristics.

Parses catalog slips ("Title - X", "Author - Y", ...), title pages (BY / OF /
OR markers), imprint and year lines, and applies noise filters so that editors,
translators, folio labels, honorifics, place fragments and prose sentences are
never recorded as the author.
"""

import re
from difflib import SequenceMatcher

# ---------------------------------------------------------------- roles/noise

ROLE_RE = re.compile(
    r"\b(EDITED\s+BY|EDITOR|TRANSLATED\s+BY|TRANSLATOR|TRANSLATED\s+INTO|"
    r"COMMENTAR(?:Y|ATOR)|ANNOTATED\s+BY|REVISED\s+BY|SUPERINTENDED\s+BY|"
    r"WITH\s+A\s+(?:PREFACE|FOREWORD|INTRODUCTION)|PREFACE|INTRODUCTION|"
    r"FOREWORD|APPENDIX|INDEX|BIBLIOGRAPHY)\b",
    re.IGNORECASE,
)
def _fuzzy_role_tokens(line: str) -> str | None:
    """Detect role prefixes garbled by OCR ('MDITED BY', 'TRANSLATED 8Y', ...)."""
    tokens = re.findall(r"[A-Za-z]+", line.lower())[:3]
    if len(tokens) < 2:
        return None
    role_words = {
        "edited": "editor", "translat": "translator", "annotated": "editor",
        "revised": "editor", "superintended": "editor",
    }
    for i, tok in enumerate(tokens[:-1]):
        if tok in ("by", "8y"):
            continue
        best, ratio = None, 0.0
        for role in role_words:
            r = SequenceMatcher(None, tok, role).ratio()
            if r > ratio:
                best, ratio = role, r
        if best and ratio >= 0.72 and tokens[i + 1] in ("by", "8y"):
            return role_words[best]
        if best and ratio >= 0.78 and i == 0 and len(tokens) >= 2 and tokens[1].startswith("b"):
            return role_words[best]
    return None


ROLE_PREFIX_RE = re.compile(
    r"^\s*(EDITED BY|TRANSLATED BY|ANNOTATED BY|REVISED BY|SUPERINTENDED BY|"
    r"EDITOR[:.]?|TRANSLATOR[:.]?)\s*[:.]?\s*(.*)$",
    re.IGNORECASE,
)
BY_RE = re.compile(r"^\s*(?:WRITTEN\s+BY|COMPOSED\s+BY|BY)\s*[:.]?\s*(.*)$", re.IGNORECASE)

PLACE_WORDS = {
    "bengal", "madras", "bombay", "calcutta", "calculta", "calcatta", "london",
    "delhi", "poona", "pune", "benares", "varanasi", "india", "jammu", "kashmir",
    "mysore", "madras for", "for", "london for", "trichinopoly", "tanjore",
    "srinagar", "lahore", "allhabad", "allahabad", "lucknow", "patna", "baroda",
}
HONORIFIC_RE = re.compile(
    r"\b(His|Her)\s+Highness\b|\bH\.?\s*H\.?\b|\bMaharaja\b|\bRaja\b|\bSri\b|"
    r"\bShri\b|\bPandit\b|\bPt\.?\b|\bDr\.?\b|\bM\.?A\.?\b|\bSastri\b|\bShastri\b|"
    r"\bAcharya\b|\bBhandarkar\b",
    re.IGNORECASE,
)
FOLIO_RE = re.compile(r"^\s*folios?\s*\d*", re.IGNORECASE)
PLACE_LINE_RE = re.compile(
    r"^\s*(" + "|".join(sorted(PLACE_WORDS, key=len, reverse=True)) + r")\s*(for)?\s*[.:,]?\s*$",
    re.IGNORECASE,
)
IMPRINT_RE = re.compile(
    r"\b(PRESS|PUBLISHED|PRINTED|MESSRS|UNIVERSITY|SENATE HOUSE|ACADEMY|"
    r"ORIENTAL(?:AL)? INSTITUTE|LIBRARY|LIBRARIAN|TRUST|GOVERNMENT\s+PRESS|"
    r"MANDIR|MINDIR|TEMPLE|GRANTHAMALA|PUSTAKALAYA|SERIES|OFFICE|SADAS|"
    r"SARASVATI\s+BHAVANA)\b",
    re.IGNORECASE,
)
STOPWORDS = {
    "the", "and", "that", "with", "from", "this", "was", "were", "which", "have",
    "has", "had", "for", "not", "are", "but", "his", "her", "they", "their",
    "been", "will", "would", "into", "upon", "about", "there", "then", "than",
    "some", "what", "when", "also", "more", "very", "such", "each", "other",
    "work", "book", "text", "study", "being", "made", "under", "after", "before",
}
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")
SAMVAT_RE = re.compile(r"\b(?:Samvat|Sanvat|\bS\.\s?|V\.S\.?)\s*(\d{3,4})", re.IGNORECASE)
SHAKA_RE = re.compile(r"\b(?:Shaka|Śaka|Saka)\s*(\d{3,4})", re.IGNORECASE)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
# Invalid Devanagari: virama directly followed by a vowel sign (broken conjuncts
# typical of noisy Sanskrit OCR such as 'क्ृत').
DEVANAGARI_GARBLED_RE = re.compile(r"्[\u093E-\u094A\u094C\u0943\u0949\u0902\u0903]")
JUNK_CHARS_RE = re.compile(r"['\"`|~^_@#*{}\[\]<>!]")


def garble_score(text: str) -> float:
    """Fraction of junk characters plus invalid-Devanagari sequences."""
    if not text:
        return 0.0
    junk = len(JUNK_CHARS_RE.findall(text)) + len(DEVANAGARI_GARBLED_RE.findall(text))
    return junk / len(text)
BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
GUJARATI_RE = re.compile(r"[\u0A80-\u0AFF]")
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
ORIYA_RE = re.compile(r"[\u0B00-\u0B7F]")
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_DIACRITICS_RE = re.compile(r"[āīūṛṝḷḹṅñṭḍṇśṣḥṃĀĪŪṚṜḶḸṄÑṬḌṆŚṢḤṂ]")

HINDI_MARKERS = {"है", "हैं", "का", "की", "के", "और", "में", "से", "को", "यह", "वह", "नहीं"}
MARATHI_MARKERS = {"आहे", "आहेत", "प्रमाणे", "त्या", "नाही", "आणि", "म्हणजे", "करू", "येथे", "तेथे"}
SANSKRIT_MARKERS = {
    "यः", "स्य", "तु", "एव", "च", "हि", "नाम", "तथा", "अस्ति", "इति", "॥", "ऽ",
    "सर्व", "भवति", "कृते", "मध्ये",
}

SLIP_LINE_RE = re.compile(
    r"^\s*(Title|Author|Subject|Creator|Language|Pages|Publication\s+Year|Barcode)\s*[-–:]\s*(.*?)\s*$",
    re.IGNORECASE,
)
# Possessive title-page style: "<AUTHOR>'S" on its own line, or
# "<AUTHOR>'S <TITLE>" inline ('S / 's / ’S; OCR keeps the apostrophe).
POSSESSIVE_INLINE_RE = re.compile(r"^(.{3,60}?)[''’]S\.?\s+(.{3,60})$", re.IGNORECASE)
POSSESSIVE_LINE_RE = re.compile(r"^(.{3,60}?)[''’]S\.?\s*$", re.IGNORECASE)
OF_LINE_VARIANTS = {"OF", "0F", "O F", "OF'", "OF."}
DANDA_RE = re.compile(r"[।॥]")

SOURCE_PATTERNS = [
    (re.compile(r"eGangotri", re.IGNORECASE), "eGangotri"),
    (re.compile(r"Dharmartha\s+Trust", re.IGNORECASE), "Dharmartha Trust J&K"),
    (re.compile(r"Digital\s+Library\s+of\s+India|\bDLI\b"), "Digital Library of India"),
    (re.compile(r"Internet\s+Archive|archive\.org", re.IGNORECASE), "Internet Archive"),
    (re.compile(r"Google\s+Books", re.IGNORECASE), "Google Books"),
    (re.compile(r"Raghunatha\s+Temple\s+MSS", re.IGNORECASE), "Shri Raghunatha Temple MSS Library, Jammu"),
]

CITY_TO_STATE = {
    "madras": "Tamil Nadu", "calcutta": "West Bengal", "calculta": "West Bengal",
    "bombay": "Maharashtra", "poona": "Maharashtra", "pune": "Maharashtra",
    "delhi": "Delhi", "benares": "Uttar Pradesh", "varanasi": "Uttar Pradesh",
    "allahabad": "Uttar Pradesh", "lucknow": "Uttar Pradesh", "lahore": "Punjab",
    "jammu": "Jammu & Kashmir", "srinagar": "Jammu & Kashmir", "mysore": "Karnataka",
    "trichinopoly": "Tamil Nadu", "tanjore": "Tamil Nadu", "patna": "Bihar",
    "baroda": "Gujarat", "adyar": "Tamil Nadu", "trivandrum": "Kerala",
    "anchal": "Kerala", "hyderabad": "Telangana", "nagpur": "Maharashtra",
    "gwalior": "Madhya Pradesh", "jaipur": "Rajasthan", "udipur": "Rajasthan",
    "udaipur": "Rajasthan", "bhuvaneswar": "Odisha", "cuttack": "Odisha",
    "gaya": "Bihar", "pondicherry": "Puducherry", "annamalainagar": "Tamil Nadu",
    "hattiangadi": "Karnataka", "dharwar": "Karnataka", "ankola": "Karnataka",
}


def _clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip(" \t|·•")


def _is_sentence_like(text: str) -> bool:
    words = re.findall(r"[A-Za-z\u0900-\u097F]+", text)
    if not words:
        return False
    if len(words) > 8:
        return True
    if len(words) >= 5:
        stops = sum(1 for w in words if w.lower() in STOPWORDS)
        if stops >= 3:
            return True
    return text.rstrip().endswith((".", "।", "?", "!")) and len(words) > 6


def is_plausible_author(text: str) -> bool:
    """Reject editors, honorific-only lines, folio labels, places, prose, junk."""
    t = _clean_line(text).strip(" .,-")
    if not t or len(t) < 3:
        return False
    if not re.match(r"^[A-Za-z\u0900-\u097F]", t):
        return False
    if t[0].isascii() and t[0].islower():
        return False
    if re.search(r"\.\s+\w", t):
        return False
    if DEVANAGARI_GARBLED_RE.search(t):
        return False
    if ROLE_RE.search(t):
        return False
    if re.search(r"\bEDITOR\b", t, re.IGNORECASE):
        return False
    if re.match(r"^\s*(His|Her)\s+Highness", t, re.IGNORECASE):
        return False
    if FOLIO_RE.match(t):
        return False
    if PLACE_LINE_RE.match(t):
        return False
    stripped = t.strip(" .,")
    if re.fullmatch(r"[\d\s.,/\-]+", stripped):
        return False
    if YEAR_RE.search(stripped) and len(stripped) < 12:
        return False
    if IMPRINT_RE.search(stripped):
        return False
    words = stripped.split()
    if len(words) > 7:
        return False
    if _is_sentence_like(stripped):
        return False
    if len(words) == 1 and len(stripped) < 4 and stripped.islower():
        return False
    if stripped.lower() in PLACE_WORDS:
        return False
    if CREDENTIAL_RE.search(stripped):
        return False
    if re.search(r"\d", stripped):
        return False
    if re.search(r"[:()\[\]{}]", stripped):
        return False
    if re.search(r"\bby\b", stripped, re.IGNORECASE):
        return False
    if garble_score(t) > 0.04:
        return False
    return True


def author_confidence(text: str) -> int:
    t = _clean_line(text).strip(" .,")
    score = 50
    words = t.split()
    if len(words) >= 2:
        score += 15
    if words and all(w[0].isupper() or w.isupper() for w in words):
        score += 20
    if HONORIFIC_RE.search(t):
        score += 10
    if LATIN_DIACRITICS_RE.search(t) or DEVANAGARI_RE.search(t):
        score += 5
    if re.search(r"\d", t):
        score -= 15
    if len(words) == 1:
        score -= 10
    return max(0, min(100, score))


def parse_slip(text: str) -> dict:
    """Catalog-slip lines: Title - X / Author - Y / Language - ... / Pages - ..."""
    out = {}
    for line in text.splitlines():
        m = SLIP_LINE_RE.match(line)
        if not m:
            continue
        key, val = m.group(1).lower().replace("publication year", "year"), m.group(2).strip()
        if key == "pages":
            digits = re.search(r"\d+", val)
            out["pages"] = digits.group(0) if digits else val
        else:
            out[key] = val
    return out


LABEL_COLON_RE = re.compile(r"^[A-Za-z][A-Za-z ]{1,18}\s*:\s*\S")
TRAILING_STOP_RE = re.compile(r"\b(of|the|and|to|by|for|in|on|from|with)$", re.IGNORECASE)


def _looks_like_title(text: str) -> bool:
    t = _clean_line(text)
    if not t or len(t) > 90 or len(t) < 3:
        return False
    if SLIP_LINE_RE.match(t) or LABEL_COLON_RE.match(t):
        return False
    if NOTICE_WORDS_RE.search(t):
        return False
    if DANDA_RE.search(t):
        return False
    if len(DEVANAGARI_RE.findall(t)) > 0 and len(t.split()) > 6:
        return False
    if garble_score(t) > 0.04:
        return False
    if NON_TITLE_RE.search(t):
        return False
    if re.search(r"\.\s+\w", t):
        return False
    if t.upper() in {"THE", "A", "AN", "BY", "OF", "OR", "TO"}:
        return False
    first = t[0]
    if first.isascii() and first.islower():
        return False
    words = t.rstrip(" .,").split()
    if words and words[-1].lower() in ("of", "the", "and", "to", "by", "for",
                                       "in", "on", "from", "with"):
        return False
    if ROLE_RE.search(t) or IMPRINT_RE.search(t):
        return False
    # Author plausibility with ':' relaxed (real titles contain colons);
    # digits still disqualify, so shelf-marks and junk stay out.
    t_relaxed = t.replace(":", "-")
    if is_plausible_author(t_relaxed) and len(t.split()) <= 6 and not _is_sentence_like(t):
        return True
    return False


def _is_imprint(text: str) -> bool:
    return bool(IMPRINT_RE.search(text)) and not _is_sentence_like(text)


def match_role(line: str) -> tuple[str, str] | None:
    """Return (role, rest) if the line is an EDITED BY / TRANSLATED BY prefix,
    tolerating OCR-garbled role words ('MDITED BY')."""
    m = ROLE_PREFIX_RE.match(line)
    if m and not _is_sentence_like(line):
        role = "editor" if "edit" in m.group(1).lower() else "translator"
        return role, _clean_line(m.group(2))
    fuzzy = _fuzzy_role_tokens(line)
    if fuzzy:
        rest = re.sub(
            r"^\s*[A-Za-z]+\s+(?:BY|8Y)\b\s*[:.]?\s*", "", line, flags=re.IGNORECASE
        )
        if not _is_sentence_like(rest or line):
            return fuzzy, _clean_line(rest)
    return None


def _clean_author_name(text: str) -> str:
    t = _clean_line(text).strip(" .,-–")
    t = re.sub(r"[''’]S\.?$", "", t, flags=re.IGNORECASE)
    return t.strip()


def extract_title_author_from_page(page_text: str) -> dict:
    """Extract title / author / editor from one title-page text block.

    Handles: '<TITLE> / OF / <AUTHOR>' (line following a standalone OF line, or
    inline '<title> of <author>'), 'BY <AUTHOR>' / 'BY' followed by the name on
    the next line(s), and 'OR <alternative title>'.  Role lines (EDITED BY,
    TRANSLATED BY, ...) are captured as contributors, never as the author.
    """
    result = {"title": "", "alt_title": "", "author": "", "editor": "",
              "translator": "", "contributors": []}
    lines = [_clean_line(l) for l in page_text.splitlines()]
    lines = [l for l in lines if l]
    if not lines:
        return result

    i = 0
    title_lines = []
    author_idx = None
    while i < len(lines):
        line = lines[i]
        upper = line.upper().strip(" .:;,")
        compact = re.sub(r"\s+", "", upper)

        if compact in {"OF", "0F"}:
            j = i + 1
            while j < len(lines):
                cand = lines[j]
                role = match_role(cand)
                if role:
                    if role[1] and is_plausible_author(role[1]):
                        result["contributors"].append(role[1])
                    j += 1
                    continue
                if is_plausible_author(cand):
                    if not result["author"]:
                        result["author"] = _clean_author_name(cand)
                        author_idx = i
                break
            i += 1
            continue

        if re.match(r"^O\s?F\s*[:.]?\s+\S", line):
            rest = re.sub(r"^O\s?F\s*[:.]?\s+", "", line).strip(" .,")
            if is_plausible_author(rest):
                if not result["author"]:
                    result["author"] = _clean_author_name(rest)
                    author_idx = i
            i += 1
            continue

        poss_line = POSSESSIVE_LINE_RE.match(line)
        poss_inline = POSSESSIVE_INLINE_RE.match(line)
        if poss_inline and not _is_sentence_like(line):
            cand = _clean_author_name(poss_inline.group(1))
            if is_plausible_author(cand):
                if not result["author"]:
                    result["author"] = cand
                    author_idx = i
                if not result["title"] and _looks_like_title(poss_inline.group(2)):
                    result["title"] = _clean_line(poss_inline.group(2))
                i += 1
                continue
        elif poss_line:
            cand = _clean_author_name(poss_line.group(1))
            if is_plausible_author(cand):
                if not result["author"]:
                    result["author"] = cand
                    author_idx = i
                i += 1
                continue

        if upper == "OR":
            j = i + 1
            alt = []
            while j < len(lines):
                nxt = lines[j]
                nu = nxt.upper().strip(" .:;,")
                if (nu in ("OF", "BY") or match_role(nxt) or _is_imprint(nxt)
                        or not _looks_like_title(nxt)):
                    break
                alt.append(nxt)
                j += 1
            if alt:
                result["alt_title"] = " ".join(alt)
            i = j
            continue

        role = match_role(line)
        if role:
            role_name, rest = role
            target = "editor" if role_name == "editor" else "translator"
            if rest and is_plausible_author(rest):
                if not result[target]:
                    result[target] = rest.strip(" .,")
            elif not rest:
                j = i + 1
                while j < len(lines):
                    cand = lines[j].strip(" .,")
                    if is_plausible_author(cand) and not _is_imprint(cand):
                        if not result[target]:
                            result[target] = cand
                        break
                    j += 1
                i = j + 1
                continue
            i += 1
            continue

        by_m = BY_RE.match(line)
        if by_m and not _is_sentence_like(line):
            rest = _clean_line(by_m.group(1))
            if rest and is_plausible_author(rest):
                result["author"] = rest.strip(" .,")
                author_idx = i
            else:
                j = i + 1
                collected = []
                while j < len(lines):
                    cand = lines[j]
                    cu = cand.upper().strip(" .:;,")
                    if (cu in ("OF", "OR") or match_role(cand) or _is_imprint(cand)
                            or FOLIO_RE.match(cand) or PLACE_LINE_RE.match(cand)):
                        break
                    if is_plausible_author(cand):
                        collected.append(cand.strip(" .,"))
                        j += 1
                        continue
                    break
                if collected:
                    result["author"] = ", ".join(collected)
                    author_idx = i
                i = j
                continue
            i += 1
            continue

        # Inline '<TITLE> of <AUTHOR>' / '<TITLE> BY <AUTHOR>' inside scanned
        # books (either case; the title part stays in the filename rule).
        inline_of = re.match(r"^(.{3,80}?)\s+\b(?:of|OF|Of)\b\s+(.{2,60})$", line)
        inline_by = re.match(r"^(.{3,80}?)\s+\b(?:by|BY|By)\b\s+(.{2,60})$", line)
        inline = inline_of or inline_by
        if (inline and not ROLE_RE.search(line)
                and not _is_imprint(inline.group(1))
                and _looks_like_title(inline.group(1))
                and not _is_sentence_like(inline.group(2))):
            left, right = inline.group(1).strip(" .,"), inline.group(2).strip(" .,")
            if is_plausible_author(right):
                if not result["author"]:
                    result["author"] = _clean_author_name(right)
                    author_idx = i
                if not result["title"] and _looks_like_title(left):
                    result["title"] = left
                i += 1
                continue

        if not result["title"] and _looks_like_title(line) and not _is_sentence_like(line):
            words = line.split()
            person_like = (
                is_plausible_author(line)
                and author_confidence(line) >= 70
                and len(words) <= 3
            )
            title_lines.append((i, line, person_like))
        i += 1

    if title_lines:
        if result["author"] and author_idx is not None:
            # A title normally precedes the author marker (OF / BY / 'S);
            # fall back to all candidates only when nothing preceded it.
            pre = [t for t in title_lines if t[0] < author_idx]
            pool = pre or title_lines
        else:
            pool = [t for t in title_lines if not t[2]] or title_lines
        best = max(pool, key=lambda t: len(t[1]))
        result["title"] = best[1]

    # Author-only page: the whole page is one person name (e.g. a half-title
    # showing just 'BHATTA LAKSMIDHARA').  Only for very short pages, so full
    # title pages are never mistaken for names.
    if not result["author"] and len(lines) <= 3:
        for line in lines:
            words = line.split()
            if (is_plausible_author(line) and author_confidence(line) >= 75
                    and 1 <= len(words) <= 4 and not _is_sentence_like(line)
                    and not re.search(r"\b(?:AND|&|OF)\b", line, re.IGNORECASE)):
                result["author"] = _clean_author_name(line)
                break
    return result


NOTICE_WORDS_RE = re.compile(
    r"\b(copyright|purposes|commercial|domain|discoverable|preserved|online|"
    r"world's|digitized by google|terms of use|removal)\b",
    re.IGNORECASE,
)
NON_TITLE_RE = re.compile(
    r"\b(barcode|ean|ucc|licensed|postage|pre-pay|post\b|posted|postal|"
    r"professor|lecturer|fellow|principal|registrar|curator|secretary)\b"
    r"|^\s*\d[\d\s]*$"
    r"|^[A-Za-z]{1,5}[\s\d.=]+$"
    r"|\bindl?\b\s*[\d.]",
    re.IGNORECASE,
)
CREDENTIAL_RE = re.compile(
    r"\b(professor|lecturer|fellow|principal|author\s+of|editor\s+of|"
    r"assistant\s+librarian|late\s+of)\b",
    re.IGNORECASE,
)


def normalize_title(text: str) -> str:
    t = _clean_line(text).strip(" .,")
    t = re.sub(r"(?<=[A-Za-z]):(?=[A-Za-z])", "-", t)
    t = re.sub(r"[._]{2,}", " ", t)
    return re.sub(r"\s+", " ", t).strip()


CITY_FIXES = {
    "CALCUITA": "CALCUTTA", "Calcuita": "Calcutta", "calcuita": "calcutta",
    "CALCULTA": "CALCUTTA", "MDRAS": "MADRAS",
}

_PUBLISHER_PATTERNS = [
    # Capitalised series / press lines
    r"(?:^|\n)\s*([A-Z][A-Z''&\.\- ]{2,50}(?:SERIES|PRESS))\s*(?:\n|$)",
    r"\b([A-Z][\w''&\.\-]{2,30}(?:\s+[A-Z][\w''&\.\-]{1,20})*\s+(?:UNIVERSITY\s+)?PRESS)\b",
    r"\bMESSRS\.?\s+([A-Z][\w''&\.\- ]{2,50})",
    r"[Pp]rinted\s+by\s+[^,\n]+,\s+at\s+(?:the\s+)?([A-Z][\w''&\.\' ]{2,50}?\s*Press)",
    # Institutional publishers stated in prose, often across line breaks
    # ('ander'/'undel' = OCR noise for 'under')
    r"[Pp]ublished\s+(?:under|ander|undel)\s+the\s+[Aa]uthority\s+of\s+(?:the\s+)?([A-Z][\w''&\.\- ]{2,50}?)[,.;\n]",
    r"[Pp]ublished\s+on\s+behalf\s+of\s+(?:the\s+)?([A-Z][\w''&\.\- ]{2,50}?)[,.;\n]",
    r"[Pp]ublished\s+for\s+(?:the\s+)?([A-Z][\w''&\.\- ]{2,50}?)[,.;\n]",
    r"\b[Pp]ublished\s+by\s+([A-Z][\w''&\.\- ]{2,50})",
]

_PUBLISHER_REJECT_RE = re.compile(
    r"\b(?:His|Her)\s+Highness\b|\bMaharaja\b|\bGovernment\b", re.IGNORECASE
)


def _valid_publisher(val: str) -> bool:
    if len(val) < 4 or _is_sentence_like(val):
        return False
    if _PUBLISHER_REJECT_RE.search(val):
        return False
    return True

_TRAILING_STOP = re.compile(
    r"\s+(?:and|for|of|the|at|in|on|by|under)\s*$", re.IGNORECASE
)


def _clean_publisher(val: str) -> str:
    val = re.sub(r"\s+", " ", val).strip(" .,;:-|")
    while True:
        trimmed = _TRAILING_STOP.sub("", val).strip()
        if trimmed == val or not trimmed:
            break
        val = trimmed
    return val


def extract_publisher(text: str) -> str:
    collapsed = re.sub(r"[ \t]+", " ", text)
    for pattern in _PUBLISHER_PATTERNS:
        m = re.search(pattern, collapsed)
        if m:
            val = _clean_publisher(m.group(1))
            if _valid_publisher(val):
                for bad, good in CITY_FIXES.items():
                    val = re.sub(rf"\b{bad}\b", good, val)
                return val
    for line in text.splitlines():
        line = _clean_line(line)
        if not line or _is_sentence_like(line):
            continue
        if re.search(r"\bMESSRS\b", line, re.IGNORECASE):
            return re.sub(r"^.*?\bMESSRS\.?\s*", "", line, flags=re.IGNORECASE).strip(" .,") or line
        if re.search(r"\b[A-Z]+\s+(UNIVERSITY\s+)?PRESS\b", line):
            return line.strip(" .,")
    return ""


def extract_year(text: str) -> tuple[str, str]:
    """Return (year, note).  Handles CE years and Samvat/Shaka conversion."""
    m = SAMVAT_RE.search(text)
    if m:
        sv = int(m.group(1))
        if 1000 <= sv <= 2100:
            return str(sv - 57), f"converted from Samvat {sv}"
    m = SHAKA_RE.search(text)
    if m:
        sk = int(m.group(1))
        if 1000 <= sk <= 2100:
            return str(sk + 78), f"converted from Shaka {sk}"
    m = re.search(r"\bPublication Year\s*[-–:]\s*(\d{4})", text, re.IGNORECASE)
    if m:
        return m.group(1), ""
    years = [int(y) for y in YEAR_RE.findall(text)]
    years = [y for y in years if 1400 <= y <= 2035]
    if years:
        return str(min(years)), ""
    return "", ""


def detect_script_and_language(text: str, slip_lang: str = "") -> tuple[str, str]:
    """Return (script, language)."""
    counts = {
        "Devanagari": len(DEVANAGARI_RE.findall(text)),
        "Bengali": len(BENGALI_RE.findall(text)),
        "Gujarati": len(GUJARATI_RE.findall(text)),
        "Kannada": len(KANNADA_RE.findall(text)),
        "Tamil": len(TAMIL_RE.findall(text)),
        "Telugu": len(TELUGU_RE.findall(text)),
        "Malayalam": len(MALAYALAM_RE.findall(text)),
        "Oriya": len(ORIYA_RE.findall(text)),
        "Arabic": len(ARABIC_RE.findall(text)),
        "Latin": len(re.findall(r"[A-Za-z]", text)),
    }
    script = max(counts, key=counts.get) if counts else ""
    if counts.get(script, 0) < 3:
        script, language = "", ""
    else:
        language = ""
    if slip_lang:
        mapping = {
            "english": "English", "sanskrit": "Sanskrit", "hindi": "Hindi",
            "marathi": "Marathi", "sanskrit and english": "Sanskrit, English",
            "sanskrit & english": "Sanskrit, English",
        }
        language = mapping.get(slip_lang.strip().lower(), slip_lang.strip().title())
        if not script:
            script = "Devanagari" if language in ("Sanskrit", "Hindi", "Marathi") else "Latin"
        return script, language

    if script == "Devanagari":
        words = set(re.findall(r"[\u0900-\u097F]+", text))
        scores = {
            "Hindi": len(words & HINDI_MARKERS),
            "Marathi": len(words & MARATHI_MARKERS),
            "Sanskrit": len(words & SANSKRIT_MARKERS),
        }
        best = max(scores, key=scores.get)
        language = best if scores[best] > 0 else "Sanskrit"
    elif script == "Latin":
        diacritics = len(LATIN_DIACRITICS_RE.findall(text))
        language = "Sanskrit" if diacritics >= 2 else "English"
    elif script:
        language = ""
    return script, language


def detect_source(text: str) -> str:
    for pattern, name in SOURCE_PATTERNS:
        if pattern.search(text):
            return name
    return ""


def detect_state(text: str) -> str:
    low = text.lower()
    for city, state in CITY_TO_STATE.items():
        if re.search(rf"\b{re.escape(city)}\b", low):
            return state
    if "j&k" in low:
        return "Jammu & Kashmir"
    return ""
