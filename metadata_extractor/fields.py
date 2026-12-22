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
    r"^\s*(EDITED(?:\s+BY)?|TRANSLATED(?:\s+BY)?|ANNOTATED(?:\s+BY)?|REVISED(?:\s+BY)?|SUPERINTENDED(?:\s+BY)?|"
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
JUNK_CHARS_RE = re.compile(r"[\"`|~^_@#*{}\[\]<>!]")


def garble_score(text: str) -> float:
    """Fraction of junk characters plus invalid-Devanagari sequences."""
    if not text:
        return 0.0
    junk = len(JUNK_CHARS_RE.findall(text)) + len(DEVANAGARI_GARBLED_RE.findall(text))
    return junk / len(text)


# Phrases that mark a value as commentary ABOUT a person, not the person:
# 'Khunberia, a descendant of the author', 'X, connected with Y',
# 'X is an epitome of Y'.  A descendant/descriptive tail must never be kept.
OF_THE_AUTHOR_RE = re.compile(
    r"\b(?:of the author|descendant|grandson|descendang|compiler|colophon)\b",
    re.IGNORECASE,
)
# Dedication / preface phrases ('With respect and admiration', 'In gratitude')
# extracted from all-caps dedication blocks — never person names.
ABSTRACT_NOUNS = {
    "respect", "admiration", "gratitude", "homage", "affection", "remembrance",
    "devotion", "humility", "regards", "thanks", "thankfulness", "obliged",
    "sincere", "faithful", "humble", "servant", "friend", "kindness", "memories",
}
# Library/catalog entry style: 'JUDGE, H. M' / 'KHISTE, PANDIT NARAYANA ...' —
# surname-first inverted names appear in book lists, not on title pages.
CATALOG_INVERTED_RE = re.compile(r"^([A-Z][A-Z\s.'\-]+),\s+(.+)$")
INITIALS_TAIL_RE = re.compile(r",\s*(?:[A-Z]\.\s*)+[A-Z]?\s*$")
TRAILING_CREDENTIAL_RE = re.compile(
    r"\s*,?\s*(?:M\.?A\.?|B\.?A\.?|B\.?L\.?|M\.?R\.?A\.?S\.?|F\.?R\.?A\.?S\.?|"
    r"M\.?A\s*\([^)]*\)|B\.?A\s*\([^)]*\))\s*$",
    re.IGNORECASE,
)
CONNECTED_WITH_RE = re.compile(r"^(.*?)\s*,?\s*connected with\s+(.+)$", re.IGNORECASE)
EPITOME_RE = re.compile(r"^(.*?)\s+is an epitome of\b", re.IGNORECASE)
CATEGORY_SUFFIX_RE = re.compile(
    r"\s*(?:Literature|Collection|Manuscripts|Catalogue|Catalog|Series|Miscellany|"
    r"Periodicals|Translations)\s*$",
    re.IGNORECASE,
)
CATALOG_PREFIX_RE = re.compile(r"^\s*MSS\b", re.IGNORECASE)

# Devanagari participle patterns: '<name>कृत', '<name>विरचित' (composed by),
# '<name>प्रणीत', '<name>रचित' — the standard Sanskrit/Hindi author markers
# printed under or beside the title on Devanagari title pages.
DEVANAGARI_AUTHOR_PARTICIPLES = ("कृत", "विरचित", "प्रणीत", "रचित", "लिखित")
DEVANAGARI_AUTHOR_RE = re.compile(
    r"([\u0900-\u097F][\u0900-\u097F ]{2,29}?)"
    r"(?:विरचित|प्रणीत|लिखित|कृत|(?<!वि)(?<!सु)रचित)(?:ा|े|ाम्)?(?![\u0900-\u097F])"
)
# Publisher markers inside Devanagari imprints: यन्त्रालय / यंत्रालय (press),
# मुद्रालय, प्रेस, प्रकाशित (published), मुद्रित (printed), पता (address).
DEVANAGARI_PUB_LINE_RE = re.compile(
    r"(?:यन्त्रालय|यंत्रालय|यन्त्रालये|मुद्रालय|प्रेस|प्रकाशित|मुद्रित|प्रकाशक|कार्यालय|कायालय)"
)
DEVANAGARI_PATTA_RE = re.compile(r"^\s*पत्?त?ा?\s*[:\-\u2013]+\s*(.+)$")
DEVANAGARI_GENITIVE_SUFFIX_RE = re.compile(
    r"(?:श्रेष्ठिना|श्रेष्टिना|श्रेष्ठी|द्वारा|इत्यादि|साहित)\s*$"
)


def normalize_author_phrase(text: str) -> str:
    """Clean one author candidate value.

    'Kamandaka is an epitome of Kautilya' -> 'Kamandaka';
    'Vetalapanchavimshati, connected with Bhartrihari' -> 'Bhartrihari';
    'Khunberia, a descendant of the author, The' -> '' (descriptive noise);
    'Tantra Literature' / 'Jangamwadi Math Collection' -> '' (category labels).
    """
    t = _clean_line(text).strip(" .,;:-")
    if not t:
        return ""
    if OF_THE_AUTHOR_RE.search(t):
        return ""
    m = EPITOME_RE.match(t)
    if m and is_plausible_author(m.group(1)):
        return _clean_author_name(m.group(1))
    m = CONNECTED_WITH_RE.match(t)
    if m:
        head, tail = m.group(1).strip(" .,"), m.group(2).strip(" .,")
        # 'X, connected with Y': Y is the person, X the described work.
        cand = tail if is_plausible_author(tail) else (head if is_plausible_author(head) else "")
        return _clean_author_name(cand) if cand else ""
    if CATEGORY_SUFFIX_RE.search(t) and not re.search(r"[ािीुूेैोौ]", t):
        return ""
    if CATALOG_PREFIX_RE.match(t):
        return ""
    # Work-title fragments ('THE PHILOSOPHY', 'THE S'ATAKAS') are not persons
    if re.match(r"^the\s+\S", t, re.IGNORECASE):
        return ""
    return t


def name_similarity(a: str, b: str) -> float:
    """Similarity between two person-name spellings (0-1), tolerant of OCR
    garble and word order: max of sequence ratio and token overlap."""
    norm = lambda s: re.sub(r"\s+", " ", (s or "").lower()).strip(" .,")
    a_tokens = set(re.findall(r"[a-z\u0900-\u097F]+", norm(a)))
    b_tokens = set(re.findall(r"[a-z\u0900-\u097F]+", norm(b)))
    if not a_tokens or not b_tokens:
        return 0.0
    jaccard = len(a_tokens & b_tokens) / len(a_tokens | b_tokens)
    seq = SequenceMatcher(None, norm(a), norm(b)).ratio()
    return max(jaccard, seq)


def fuller_title(filename_title: str, inbook_title: str) -> str:
    """Validation for task 2: pick the more complete form of a book title.

    The in-book title wins only when it is a strict, longer extension of the
    filename title after normalisation (same prefix, extra words at the end,
    e.g. filename 'Kavya Prakasha' vs in-book 'KAVYA PRAKASHA OF MAMMATA').
    Returns the title to use ('' means keep the filename title unchanged).
    """
    fn = re.sub(r"[^a-z0-9\u0900-\u097F]+", " ", (filename_title or "").lower()).strip()
    ib = re.sub(r"[^a-z0-9\u0900-\u097F]+", " ", (inbook_title or "").lower()).strip()
    if not fn or not ib or fn == ib:
        return ""
    if ib.startswith(fn) and len(ib) - len(fn) >= 4:
        return inbook_title.strip()
    return ""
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
    # Sentence check must tolerate personal initials ('M.M. Ruchi Datta'):
    # strip single-letter initials before looking for mid-sentence periods.
    no_initials = re.sub(r"\b[A-Z]\.", "", t)
    if re.search(r"\.\s+\w", no_initials):
        return False
    if re.search(r"[:()\[\]{}]", stripped):
        return False
    if re.search(r"\bby\b", stripped, re.IGNORECASE):
        return False
    if OF_THE_AUTHOR_RE.search(t):
        return False
    if CATALOG_PREFIX_RE.match(t):
        return False
    if (CATEGORY_SUFFIX_RE.search(t) and not DEVANAGARI_RE.search(t)
            and len(stripped.split()) <= 4):
        return False
    # Printer/publisher firms are never authors
    if re.search(r"&\s*(?:CO|SONS|COMPANY|BROS)\b", stripped, re.IGNORECASE):
        return False
    # 'Kumirila Bhatta, and the still moro' — a prose continuation, never a name
    if re.search(r",\s+and\b", stripped, re.IGNORECASE):
        return False
    # 'Tirthavivecana-kanda is the ei...' — prose fragments, never names
    if re.search(r"\b(?:is|are|was|were)\b", stripped, re.IGNORECASE):
        return False
    # 'Bas-Bareilly, North-West' — a place with a region tail, not a person
    if re.search(r",\s*(?:North|South|East|West)\b", stripped, re.IGNORECASE):
        return False
    # Dedication phrases: every word is a common/abstract word
    alpha_tokens = [w.lower() for w in re.findall(r"[A-Za-z]+", stripped)]
    if alpha_tokens and len(alpha_tokens) >= 2 and all(
            w in STOPWORDS or w in ABSTRACT_NOUNS for w in alpha_tokens):
        return False
    # Case-erratic OCR junk like 'ORIENTA WoRK' ('Collection of Oriental Work'):
    # a word that is neither all-caps nor title-case yet carries 2+ capitals
    # mid-word.  Mc/Mac/O' names ('McDonald') are title-case in practice but
    # str.istitle() says False, so they are exempted explicitly.
    for token in re.findall(r"[A-Za-z']+", stripped):
        if re.match(r"^(?:M['cC]|Mac|Mc|O')", token):
            continue
        if (len(token) > 2 and not token.isupper() and not token.istitle()
                and sum(1 for ch in token if ch.isupper()) >= 2):
            return False
    m = CATALOG_INVERTED_RE.match(stripped)
    if m and len(m.group(1).split()) <= 1:
        tail = m.group(2)
        if (re.match(r"^[A-Z]\.", tail) or HONORIFIC_RE.search(tail)
                or len(tail.split()) > 3):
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
    limit = 160 if len(DEVANAGARI_RE.findall(t)) > 10 else 90
    if not t or len(t) > limit or len(t) < 3:
        return False
    if SLIP_LINE_RE.match(t) or LABEL_COLON_RE.match(t):
        return False
    if NOTICE_WORDS_RE.search(t):
        return False
    if DANDA_RE.search(t):
        return False
    if DEVANAGARI_RE.search(t) and re.search(r"[A-Za-z]", t):
        return False
    # 'जयमङ्गखक्रोडपच्र.नतिनि्णीतिनाप्नीमिः' — a Latin period glued inside a
    # Devanagari run is OCR junk, never title text
    if re.search(r"[\u0900-\u097F]\s*\.\s*[\u0900-\u097F]", t):
        return False
    if len(DEVANAGARI_RE.findall(t)) > 0 and len(t.split()) > 12:
        return False
    if garble_score(t) > 0.04:
        return False
    if re.search(r"[^।][|^_~]", t):
        return False
    if NON_TITLE_RE.search(t):
        return False
    # Mid-sentence periods disqualify, but 'Vol. V. DANAKANDA' /
    # 'No. XI.' style enumerations are legitimate title text.
    t_check = re.sub(r"\b(?:Vol|No|Pt|Part)s?\.\s*", "", t, flags=re.IGNORECASE)
    t_check = re.sub(r"\b[IVXLC]+\.\s+(?=[A-Z])", "", t_check)
    if re.search(r"\.\s+\w", t_check):
        return False
    if t.upper() in {"THE", "A", "AN", "BY", "OF", "OR", "TO"}:
        return False
    # A lone garbled heading ('PEEFACE' for 'PREFACE') is never a title
    import difflib
    t_words = t.rstrip(" .,").split()
    if len(t_words) == 1 and len(t_words[0]) >= 5 and difflib.get_close_matches(
            t_words[0].lower(),
            ["preface", "contents", "introduction", "abbreviations", "foreword"],
            n=1, cutoff=0.8):
        return False
    # Zero-width joiners/non-joiners inside Devanagari are OCR artefacts
    if "\u200c" in t or "\u200d" in t:
        return False
    if DEVANAGARI_RE.search(t):
        if t.rstrip().endswith("-"):
            return False
        if re.search(r"[\u0900-\u097F]-\s*[\u0900-\u097F]", t) and len(t.split()) > 4:
            return False
        if re.search(r"(?:निर्मित|विरचित|अनूदित|सम्पादित|परिष्कृत|प्रकाशित|रचित)[:ः]?", t):
            return False
    if len(t_words) == 1 and t_words[0].lower() in {
            "college", "library", "institute", "university", "mission",
            "society", "school", "museum", "press", "depot"}:
        return False
    # Series/volume numbering alone ('NO. XIV.', 'Vol. VII.') is not a title
    if re.fullmatch(r"(?i)(?:no|vol|pt|part|series|granthankah?|ग्रन्थाङ्कः?)\.?\s*"
                    r"[\dIVXLCDM\u0966-\u096F]+\.?", t.rstrip(" .,")):
        return False
    # Devanagari label lines ('अनुवादकः—', 'प्रकाशकः', 'भूमिका लेखकः—')
    # introduce translators/publishers — never a title
    if re.match(r"^\s*(?:अनुवादक|भूमिका|प्रकाशक|मुद्रक|सम्पादक|लेखक|कर्त्ता|अध्यक्ष)"
                r"[\u0900-\u097F]*\s*[:ः.\-–—]", t):
        return False
    first = t[0]
    if first.isascii() and first.islower():
        return False
    words = t.rstrip(" .,").split()
    if words and words[-1].lower() in ("of", "the", "to", "by", "for",
                                       "in", "on", "from", "with"):
        return False
    if ROLE_RE.search(t) or IMPRINT_RE.search(t):
        return False
    # Author plausibility with ':' relaxed (real titles contain colons);
    # digits still disqualify, so shelf-marks and junk stay out.
    t_relaxed = t.replace(":", "-")
    t_relaxed = re.sub(r"\b(?:Vol|No|Pt|Part)s?\.\s*", "", t_relaxed, flags=re.IGNORECASE)
    t_relaxed = re.sub(r"\b[IVXLC]+\.\s+(?=[A-Z])", "", t_relaxed)
    if is_plausible_author(t_relaxed) and (len(t.split()) <= 6
                                           or (DEVANAGARI_RE.search(t)
                                               and len(t.split()) <= 12)) \
            and not _is_sentence_like(t):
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
    # 'Bhartrhari, M. B.' -> 'Bhartrhari'; 'NARAYAN CHANDRA BANDYOPADHYAYA, M.A'
    # -> 'NARAYAN CHANDRA BANDYOPADHYAYA' (initials/credentials are not names)
    for _ in range(2):
        t = INITIALS_TAIL_RE.sub("", t.strip(" .,"))
        t = TRAILING_CREDENTIAL_RE.sub("", t.strip(" .,"))
    t = t.strip(" .,")
    # 'Sri VAIDYANATHA DIXITA' -> 'VAIDYANATHA DIXITA' (honorific before an
    # all-caps name is OCR duplication of श्री; mixed-case names keep it)
    m = re.match(r"^(?:Sri|Shri|Sriman)\s+(.+)$", t)
    if m and m.group(1).isupper():
        t = m.group(1)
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
    author_name_last_idx = None
    title_start_idx = None
    # Lines right after a Devanagari label ('अनुवादकः—', 'भूमिका लेखकः—')
    # are the translator/dedication names — never title candidates.
    label_line_re = re.compile(
        r"^\s*(?:अनुवादक|भूमिका|प्रकाशक|मुद्रक|सम्पादक|लेखक|कर्त्ता|अध्यक्ष)"
        r"[\u0900-\u097F]*\s*[:ः.\-–—]")
    skip_title = 0
    while i < len(lines):
        line = lines[i]
        upper = line.upper().strip(" .:;,")
        compact = re.sub(r"\s+", "", upper)
        bare = line.strip()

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
                        author_name_last_idx = j
                break
            i += 1
            continue

        if re.match(r"^O\s?F\s*[:.]?\s+\S", line):
            rest = re.sub(r"^O\s?F\s*[:.]?\s+", "", line).strip(" .,")
            if is_plausible_author(rest):
                if not result["author"]:
                    result["author"] = _clean_author_name(rest)
                    author_idx = i
                    author_name_last_idx = i
            i += 1
            continue

        poss_line = POSSESSIVE_LINE_RE.match(line)
        poss_inline = POSSESSIVE_INLINE_RE.match(line)
        # Imprint lines ("GAEKWAD'S ORIENTAL SERIES") are publishers, and
        # their possessive must never become the author.
        if poss_line and IMPRINT_RE.search(line):
            poss_line = None
        if poss_inline and IMPRINT_RE.search(line):
            poss_inline = None
        if poss_inline and not _is_sentence_like(line):
            cand = _clean_author_name(poss_inline.group(1))
            if is_plausible_author(cand):
                if not result["author"]:
                    result["author"] = cand
                    author_idx = i
                    author_name_last_idx = i
                if not result["title"] and _looks_like_title(poss_inline.group(2)):
                    title_parts = [_clean_line(poss_inline.group(2))]
                    # The title often continues on the next line(s)
                    # ("BHARTRIHARI'S NITIS'ATAKA AND / VAIRAGYAS'ATAKA.")
                    j2 = i + 1
                    while (j2 < len(lines) and _looks_like_title(lines[j2])
                           and not match_role(lines[j2])):
                        title_parts.append(lines[j2])
                        j2 += 1
                    result["title"] = " ".join(title_parts)
                    title_start_idx = i
                i += 1
                continue
        elif poss_line:
            cand = _clean_author_name(poss_line.group(1))
            if is_plausible_author(cand):
                if not result["author"]:
                    result["author"] = cand
                    author_idx = i
                    author_name_last_idx = i
                i += 1
                continue

        if bare == "OR":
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
                author_name_last_idx = i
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
                    author_name_last_idx = j - 1
                i = j
                continue
            i += 1
            continue

        # Devanagari author markers: '<name>कृत' / '<name>विरचित' / '<name>प्रणीत'
        # printed with the title on Devanagari title pages (e.g.
        # 'श्रीविज्ञानेश्वरकृतमिताक्षरा' -> Vijnaneshvara).
        if DEVANAGARI_RE.search(line) and not result["author"]:
            dam = DEVANAGARI_AUTHOR_RE.search(line)
            if dam:
                cand = dam.group(1).strip("।॥.,-— ")
                cand = re.sub(r"^श्री", "", cand)
                # 'संस्कृत' ends in 'कृत' (composed) — a capture cut off by a
                # trailing virama ('संस्') is a common noun, never a name
                if (cand and not cand.endswith("्")
                        and not DEVANAGARI_GARBLED_RE.search(cand)
                        and not _is_sentence_like(line) and garble_score(cand) < 0.04):
                    result["author"] = cand
                    author_idx = i
                i += 1
                continue

        # Half-title style: a line starting with lowercase 'of' + a person name
        # ('of Bhartrhari' on the half-title page) is an author line.
        half_of = re.match(r"^of\s+([A-Z].{2,60})$", line)
        if half_of and not ROLE_RE.search(line):
            cand = _clean_author_name(half_of.group(1))
            if is_plausible_author(cand) and not result["author"]:
                result["author"] = cand
                author_idx = i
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

        if (not result["title"] and _looks_like_title(line)
                and not _is_sentence_like(line)
                and not _is_imprint(line) and not PLACE_LINE_RE.match(line)
                and not DEVANAGARI_PUB_LINE_RE.search(line)
                and skip_title <= 0):
            words = line.split()
            person_like = (
                is_plausible_author(line)
                and author_confidence(line) >= 70
                and len(words) <= 3
                and not re.search(r"\b(?:AND|&|OF)\b", line, re.IGNORECASE)
            )
            title_lines.append((i, line, person_like))
        if label_line_re.match(line):
            skip_title = 2
        elif skip_title > 0:
            skip_title -= 1
        i += 1

    if not result["title"] and title_lines:
        if result["author"] and author_idx is not None:
            # A title normally precedes the author marker (OF / BY / 'S);
            # fall back to all candidates only when nothing preceded it.
            pre = [t for t in title_lines if t[0] < author_idx]
            pool = pre or title_lines
        else:
            pool = [t for t in title_lines if not t[2]] or title_lines
        # Real titles span consecutive short lines ('THE' / 'NITISATAKA AND
        # VAIRAGYASATAKA' / 'OF' ...): prefer the longest consecutive run.
        runs, current = [], [pool[0]]
        for prev, entry in zip(pool, pool[1:]):
            if entry[0] == prev[0] + 1:
                current.append(entry)
            else:
                runs.append(current)
                current = [entry]
        runs.append(current)
        # Merge runs separated by a standalone 'or'/'and' connector line
        # ('PARASARA DHARMA SAMHITA / or / PARASARA SMRITI' is one title)
        merged = [runs[0]]
        for run in runs[1:]:
            gap = list(range(merged[-1][-1][0] + 1, run[0][0]))
            if len(gap) == 1 and lines[gap[0]].strip().lower() in ("or", "and", "o r"):
                merged[-1] = merged[-1] + [(gap[0], lines[gap[0]], False)] + run
            else:
                merged.append(run)
        runs = merged
        best_run = max(runs, key=lambda r: len(" ".join(t[1] for t in r)))
        result["title"] = " ".join(t[1] for t in best_run)
        title_start_idx = best_run[0][0]

    # '<TITLE> / OF / <AUTHOR> / Vol. V. DANAKANDA': a short title-like line
    # printed right after the author completes the title.
    if (result["title"] and author_idx is not None and title_start_idx is not None
            and title_start_idx < author_idx):
        j = (author_name_last_idx if author_name_last_idx is not None
             else author_idx) + 1
        cont = []
        while j < len(lines):
            if match_role(lines[j]):
                break
            if _looks_like_title(lines[j]) and not _is_imprint(lines[j]):
                cont.append(lines[j])
                j += 1
            else:
                break
        if cont and len(" ".join(cont)) <= 40:
            result["title"] = f"{result['title']}, {' '.join(cont)}"

    # Author-only page: the whole page is one person name (e.g. a half-title
    # showing just 'BHATTA LAKSMIDHARA').  Only for very short pages, so full
    # title pages are never mistaken for names.
    if not result["author"] and len(lines) <= 3 and len(title_lines) <= 1:
        for line in lines:
            words = line.split()
            if (is_plausible_author(line) and author_confidence(line) >= 75
                    and 1 <= len(words) <= 4 and not _is_sentence_like(line)
                    and not re.search(r"\b(?:AND|&|OF)\b", line, re.IGNORECASE)):
                result["author"] = _clean_author_name(line)
                if result["title"] == result["author"]:
                    result["title"] = ""
                break
    if result["author"]:
        result["author"] = normalize_author_phrase(result["author"])
    return result


NOTICE_WORDS_RE = re.compile(
    r"\b(copyright|purposes|commercial|domain|discoverable|preserved|online|"
    r"world's|digitized by google|terms of use|removal|all rights|rights reserved)\b",
    re.IGNORECASE,
)
NON_TITLE_RE = re.compile(
    r"\b(barcode|ean|ucc|licensed|postage|pre-pay|post\b|posted|postal|"
    r"professor|lecturer|fellow|principal|registrar|curator|secretary|bepartment|"
    r"contents|preface|index|introduction|abbreviations|high court|private limited|"
    r"asiatic society|ramakrishna mission|\bedited\b|\beditor\b|\btranslated\b)\b"
    r"|^\s*with\s+"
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
    # 'PUBLISHED BY\nPANDURANG JAWAJI,' — publisher named on the next line
    (r"(?is)\bpublished\s+by\s*\n\s*([A-Z][^\n]{2,60}?)[,.;\n]", False),
    # 'Published under the Authority of the Government of Travancore' —
    # the institution, not its press, is the publisher ('ander' = OCR noise)
    (r"[Pp]ublished\s+(?:under|ander|undel)\s+the\s+[Aa]uthority\s+of\s+(?:the\s+)?([A-Z][\w''&\.\- ]{2,50}?)[,.;\n]", True),
    (r"[Pp]ublished\s+on\s+behalf\s+of\s+(?:the\s+)?([A-Z][\w''&\.\- ]{2,50}?)[,.;\n]", True),
    # Firm names: 'GOPAL NARAYAN & Co.,' (after a CITY: line or standalone)
    (r"(?:^|\n)\s*[A-Z][A-Za-z ]{2,15}:\s*\n\s*([A-Z][\w''&\.\- ]{2,40}?\s*&\s*(?:Co|SONS|COMPANY|BROS)\.?)[,.\n]", False),
    (r"(?:^|\n)\s*([A-Z][\w''&\.\- ]{2,40}?\s*&\s*(?:Co|SONS|COMPANY|BROS)\.?)[,.\n]", False),
    # Bookseller imprints: 'Bombay: / SUNDER PANDURANG, / BOOKSELLER, / KALKADEVI ROAD.'
    (r"(?:^|\n)\s*([A-Z][\w''&\.\- ]{2,40}?)[,.\n]+\s*BOOKSELLER\b", False),
    # Capitalised series / press lines
    (r"(?:^|\n)\s*([A-Z][A-Z''&\.\- ]{2,50}(?:SERIES|PRESS))\s*(?:\n|$)", False),
    (r"\bMESSRS\.?\s+([A-Z][\w''&\.\- ]{2,50})", False),
    # 'PRINTED BY E. KEYS, AT THE GOVERNMENT PRESS.' (any case)
    (r"(?i)printed\s+by\s+[^,\n]+,\s+at\s+(?:the\s+)?([A-Z][\w''&\.\' ]{2,50}?\s*pr[oe]ss)", False),
    # 'PRINTED AT THE EDUCATION SOCIETY'S PRESS, CALCUTTA.' — press word kept
    # in the value; 'printed' tolerated missing/garbled ('ED AT THE ... PRESS')
    (r"(?i)(?:printed\s+)?at\s+the\s*([A-Z][\w'\u2019&\.\- ]{2,50}?\s*pr[oe]ss)\b", False),
    # 'Printed at the "Shri Venkateshwar" Steam Press, Bombay' (quoted name;
    # 'atthe' and 'Pross' OCR garble tolerated), press kept in the value
    (r'(?i)[Pp]rinted\s+at\s*(?:the)?\s*["\u201c\u2018\']?([A-Z][\w\'\u2019&\.\- ]{2,60}?'
     r'["\u201d\u2019]?\s*(?:Steam\s+)?[Pp]r[oe]ss)\b', False),
    # '... by X at the Vidya Vilas Press, Benares' (comma optional after 'by X')
    (r"\bat\s+the\s+([A-Z][\w''&\.\- ]{2,40}?\s+[Pp]r[oe]ss)\b", False),
    # Capitalised series / press names anywhere (after explicit 'printed at' forms)
    (r"\b([A-Z][\w''&\.\-]{2,30}(?:\s+[A-Z][\w''&\.\-]{1,20})*\s+(?:UNIVERSITY\s+)?[Pp]ress)\b", False),
    (r"[Pp]ublished\s+for\s+(?:the\s+)?([A-Z][\w''&\.\- ]{2,50}?)[,.;\n]", True),
    # Institutional publishers stated in prose, often across line breaks
    (r"\b((?:Department|Ministry|Directorate)\s+of\s+[A-Z][\w'', ]{2,40}?)(?:\s*\n|$)", True),
    (r"\b[Pp]ublished\s+by\s+([A-Z][\w''&\.\- ]{2,50})", False),
]

# Institutional publishers stated without press/series keywords
# ('Asiatic Society of Bengal.', 'Oriental Institute' next to a city line).
_SOCIETY_PUB_RE = re.compile(
    r"\b((?:Royal\s+|Asiatic\s+)*[A-Z][\w'.\u2019&\-]{2,30}?\s+Society\s+of\s+"
    r"[A-Z][\w'.\u2019\- ]{2,30})[.,]?"
)
_INSTITUTE_PUB_RE = re.compile(
    r"(?:^|\n)\s*(?:([A-Z][A-Za-z\u2019'.\- ]{2,20})\s*\n)?\s*"
    r"((?:Government\s+)?Oriental\s+Institute)\s*(?:,?\s*\n?\s*([A-Z][A-Za-z ]{2,15}))?",
    re.IGNORECASE,
)

# 'Government' alone is legitimate inside imprint values such as 'TRAVANCORE
# GOVERNMENT PRESS' / 'AT THE GOVERNMENT PRESS'; only royal/government
# patronage prose is rejected.
_PUBLISHER_REJECT_RE = re.compile(
    r"\b(?:His|Her)\s+Highness\b|\bMaharaja\b", re.IGNORECASE
)
_GOVERNMENT_REJECT_RE = re.compile(r"\bGovernment\b")
# Advertisement/catalog headers ('WORKS IN THE PRESS', 'BOOKS ...') and other
# non-imprint lines that merely contain the word Press/Series.
_PUBLISHER_NOISE_START_RE = re.compile(
    r"^\s*(?:WORKS|BOOKS|CATALOGUE|CATALOG|LIST|PRICE|CONTENTS|INDEX|VOL|"
    r"PAGES?|EDITION|JOURNAL|REPORT|ADMINISTRATION|REPORT)\b",
    re.IGNORECASE,
)


def _valid_publisher(val: str, allow_government: bool = False) -> bool:
    if len(val) < 5 or _is_sentence_like(val):
        return False
    if re.match(r"^\d", val):
        return False
    if _PUBLISHER_REJECT_RE.search(val):
        return False
    if _PUBLISHER_NOISE_START_RE.match(val):
        return False
    if (_GOVERNMENT_REJECT_RE.search(val) and "press" not in val.lower()
            and not allow_government):
        return False
    return True

_TRAILING_STOP = re.compile(
    r"\s+(?:and|for|of|the|at|in|on|by|under)\s*$", re.IGNORECASE
)


def _clean_publisher(val: str) -> str:
    val = re.sub(r"\s+", " ", val)
    # quotation marks around press names are never part of the name
    # (apostrophes in names like GAEKWAD'S are kept)
    val = re.sub(r"[\"\u201c\u201d]", "", val)
    val = val.strip(" .,;:-|\u2018\u2019'")
    # 'PRINTED AT THE TRAVANCORE GOVERNMENT PRESS' -> 'TRAVANCORE GOVERNMENT PRESS'
    val = re.sub(r"^\s*printed\s+at\s+the\s+", "", val, flags=re.IGNORECASE)
    val = re.sub(r"^\s*printed\s+and\s+published\s+(?:at|by)\s+the\s+", "", val, flags=re.IGNORECASE)
    # 'BY JAINENDRA PRAKASH JAIN AT SHRI JAINENDRA PRESS' -> 'JAINENDRA ...'
    val = re.sub(r"^\s*(?:published\s+)?by\s+", "", val, flags=re.IGNORECASE)
    while True:
        trimmed = _TRAILING_STOP.sub("", val).strip()
        if trimmed == val or not trimmed:
            break
        val = trimmed
    # 'Sri. S. GOPALAN. ए' — a Latin imprint never ends in Devanagari junk
    if re.search(r"[A-Za-z]{3}", val) and re.search(r"[\u0900-\u097F]", val):
        val = re.sub(r"[\u0900-\u097F][\u0900-\u097F\s.,]*$", "", val).strip(" .,;:-")
    return val


def _devanagari_imprint_ok(cand: str) -> bool:
    """Strict check for Devanagari imprint values: no Latin letters, no junk
    characters, no broken conjuncts, mostly Devanagari."""
    if not cand or DEVANAGARI_GARBLED_RE.search(cand):
        return False
    if re.search(r"[A-Za-z]", cand) or re.search(r"['\"`|~^_@#*{}\[\]<>!]", cand):
        return False
    if garble_score(cand) > 0.03:
        return False
    dev = len(DEVANAGARI_RE.findall(cand))
    return dev >= max(3, int(len(cand.replace(" ", "")) * 0.6))


# 'प्रकाशकः—' / 'अनुवादकः' / OCR garbles thereof — label lines introduce a
# role, never carry the publisher name themselves
_DEV_LABEL_LINE_RE = re.compile(
    r"^\s*(?:प्रकाशक|प्रकारक|प्रकाटक|मुद्रक|मुाद्रक|अनुवादक|सम्पादक|लेखक|कर्त्ता|भूमिका)"
    r"[\u0900-\u097F]*\s*[:ः.\-–—]"
)


def _devanagari_publisher(text: str) -> str:
    """Publisher from Devanagari imprint blocks.

    'क्षेमराज श्रीकृष्णदासश्रेष्टिना / मुम्बय्यां / स्वकीये श्रीवेङ्कटेश्वर
    स्टीम यन्त्रालये / उद्गयित्वा प्रकाशिता' -> 'क्षेमराज श्रीकृष्णदास';
    'पता:- खेमराज श्रीकृष्णदास' -> 'खेमराज श्रीकृष्णदास'.
    """
    def pub_value_ok(cand: str) -> bool:
        # OCR-garbled labels ('प्रकारकः—' for 'प्रकाशकः—') are labels, not
        # names: never return a bare label word or a trailing-label remnant.
        stripped = cand.strip(" .,।॥ः:—–-")
        if not stripped or len(stripped) < 4:
            return False
        if _DEV_LABEL_LINE_RE.match(stripped):
            return False
        if re.fullmatch(r"(?:प्रकाशक|प्रकारक|प्रकाटक|मुद्रक|मुाद्रक|अनुवादक|सम्पादक|लेखक)"
                        r"[\u0900-\u097F]{0,3}", stripped):
            return False
        return True

    lines = [_clean_line(l) for l in text.splitlines()]
    for line in lines:
        m = DEVANAGARI_PATTA_RE.match(line)
        if m:
            cand = m.group(1).strip(" .,।॥")
            if _devanagari_imprint_ok(cand) and pub_value_ok(cand):
                return cand
    for idx, line in enumerate(lines):
        if not DEVANAGARI_PUB_LINE_RE.search(line):
            continue
        # 'प्रकाशकः—' / 'मुद्रकः' label lines (also OCR garbles like
        # 'प्रकारकः'): the publisher name FOLLOWS the label, so scan
        # forward — the lines above are dedication/translator blocks that
        # must never become the publisher.
        if re.match(r"^\s*(?:प्रकाशक|प्रकारक|प्रकाटक|मुद्रक|मुाद्रक)", line):
            rest = re.sub(r"^\s*(?:प्रकाशक|प्रकारक|प्रकाटक|मुद्रक|मुाद्रक)"
                          r"\s*[:.ः]?\s*[:\-–—]*\s*", "", line).strip(" .,।॥")
            if (rest and len(rest.split()) <= 6
                    and _devanagari_imprint_ok(rest) and pub_value_ok(rest)):
                return rest
            for fwd in (1, 2):
                j = idx + fwd
                if j >= len(lines):
                    continue
                cand_line = lines[j]
                if (cand_line and len(cand_line.split()) <= 6
                        and not DANDA_RE.search(cand_line)
                        and not _is_sentence_like(cand_line)
                        and _devanagari_imprint_ok(cand_line)
                        and not DEVANAGARI_PUB_LINE_RE.search(cand_line)):
                    cand = cand_line.strip(" .,।॥")
                    if pub_value_ok(cand):
                        return cand
            continue
        for back in (2, 1):
            j = idx - back
            if j < 0:
                continue
            cand_line = lines[j]
            # Colophon context ('...यन्त्रालये मुद्रयित्वा') puts place names
            # and decree lines above the press line: reject single-word
            # candidates that are long compound run-ons or carry a locative
            # ending ('अनन्तशयने' = at Anantashayana).
            words_c = cand_line.split()
            if len(words_c) == 1 and (len(cand_line) > 14
                                      or cand_line.endswith("े")):
                continue
            if (len(words_c) <= 6
                    and not DANDA_RE.search(cand_line)
                    and not _is_sentence_like(cand_line)
                    and _devanagari_imprint_ok(cand_line)
                    and not DEVANAGARI_PUB_LINE_RE.search(cand_line)):
                cand = DEVANAGARI_GENITIVE_SUFFIX_RE.sub("", cand_line).strip(" .,।॥")
                cand = re.sub(r"^(?:स्वकीये|श्रीयुत|समस्त)\s+", "", cand)
                if cand and pub_value_ok(cand):
                    return cand
        cand = DEVANAGARI_GENITIVE_SUFFIX_RE.sub("", line).strip(" .,।॥")
        cand = re.sub(r"^(?:स्वकीये|श्रीयुत)\s+", "", cand)
        if (cand and len(cand.split()) <= 6 and not _is_sentence_like(cand)
                and _devanagari_imprint_ok(cand) and pub_value_ok(cand)):
            return cand
    return ""


_SLIP_HEADER_PUBLISHER_RE = re.compile(
    r"([A-Z][A-Za-z.'\u2019 ]{2,40}?(?:Temple\s+)?MSS\.?\s+Library)"
    r"(?:\s*,\s*([A-Z][A-Za-z ]{2,20}))?"
)


def _institutional_publisher(text: str) -> str:
    """Institutional publishers stated without press/series keywords:
    'Asiatic Society of Bengal.' / an 'Oriental Institute' line next to a city."""
    collapsed = re.sub(r"[ \t]+", " ", text)
    m = _SOCIETY_PUB_RE.search(collapsed)
    if m:
        # Dedication pages list the honouree's memberships ('...and of the
        # Asiatic Society of Italy: Corresponding Member...') — a Society
        # named near member/fellow wording is a person's affiliation, never
        # the imprint.
        window = collapsed[max(0, m.start() - 120): m.end() + 80].lower()
        if not re.search(r"\b(?:member|fellow|honorary|corresponding)\b", window):
            val = _clean_publisher(m.group(1))
            if _valid_publisher(val) and not _is_sentence_like(val):
                return val
    m = _INSTITUTE_PUB_RE.search(text)
    if m:
        city = m.group(1) or m.group(3) or ""
        val = m.group(2).title().replace("Of", "of") + (f", {city}" if city else "")
        if _valid_publisher(val, allow_government=True):
            return val
    return ""


_IMPRINT_KEYWORD_RE = re.compile(
    r"press|\u092a\u094d\u0930\u0947\u0938|\u092f\u0928\u094d\u0924\u094d\u0930\u093e\u0932\u092f|"
    r"\u092e\u0941\u0926\u094d\u0930\u093e\u0932\u092f|department|institute|society|"
    r"government|depot|series|office",
    re.IGNORECASE,
)


def publisher_has_imprint_keyword(val: str) -> bool:
    """True when the value itself carries a press/institution keyword, so it
    can be trusted even from a low-confidence OCR page."""
    return bool(_IMPRINT_KEYWORD_RE.search(val or ""))


def extract_publisher(text: str) -> str:
    collapsed = re.sub(r"[ \t]+", " ", text)
    inst = _institutional_publisher(collapsed)
    if inst:
        return inst
    for pattern, allow_government in _PUBLISHER_PATTERNS:
        m = re.search(pattern, collapsed)
        if m:
            val = _clean_publisher(m.group(1))
            if _valid_publisher(val, allow_government=allow_government):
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
            val = _clean_publisher(line.strip(" .,"))
            if val and _valid_publisher(val):
                return val
    val = _devanagari_publisher(text)
    if val and _valid_publisher(val):
        return val
    m = _SLIP_HEADER_PUBLISHER_RE.search(text)
    if m and _valid_publisher(m.group(1)):
        city = m.group(2) or ""
        return (m.group(1) + (", " + city if city else "")).strip()
    return ""


_ERA_DIGIT = r"[\d०-९]"

# Devanagari-era year statements are preserved verbatim (per the review
# sheet: 'शके १८२६, संवत् १९६१', '१९९७ विक्रमी') instead of being converted.
_ERA_PATTERNS = [
    re.compile(r"(?:शक|शके|शुके|सके)[\s\u200b-\u200f]*[:\-]?[\s\u200b-\u200f]*" + _ERA_DIGIT + r"{3,4}"),
    re.compile(r"(?:संवत्|संवद्|संवत|संवद|सं\.|वि\.?\s*सं\.?)[\s\u200b-\u200f]*" + _ERA_DIGIT + r"{3,4}"),
    re.compile(_ERA_DIGIT + r"{3,4}[\s\u200b-\u200f]*विक्रमी"),
    re.compile(r"विक्रम[\s\u200b-\u200f]*संवत्[\s\u200b-\u200f]*" + _ERA_DIGIT + r"{3,4}"),
]


def _era_year_snippets(text: str) -> list[str]:
    out = []
    for regex in _ERA_PATTERNS:
        for m in regex.finditer(text):
            snippet = re.sub(r"\s+", " ", m.group(0)).strip(" .,;:-")
            digits = re.sub(r"[^\d]", "", snippet.translate(
                str.maketrans("०१२३४५६७८९", "0123456789")))
            # OCR noise: 'संवत् ९९६१' (9961) is impossible, drop the snippet
            if not digits or not (1000 <= int(digits) <= 2100):
                continue
            if snippet and snippet not in out:
                out.append(snippet)
    return out


def extract_year(text: str) -> tuple[str, str]:
    """Return (year, note).  CE years are returned as numbers; Devanagari-era
    statements (Shaka/Samvat/Vikrami) are preserved as printed."""
    snippets = _era_year_snippets(text)
    if snippets:
        return ", ".join(snippets[:2]), "era year kept as printed"
    dev = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    for regex, conv, label in (
        (SAMVAT_RE, -57, "Samvat"), (SHAKA_RE, +78, "Shaka"),
    ):
        m = regex.search(dev) or regex.search(text)
        if m:
            era = int(m.group(1))
            if 1000 <= era <= 2100:
                return str(era + conv), f"converted from {label} {m.group(1)}"
    m = re.search(r"\bPublication Year\s*[-–:]\s*(\d{4})", text, re.IGNORECASE)
    if m:
        return m.group(1), ""
    m = re.search(r"\b(\d{4})\s*(?:ई\.?|ईस्वी|AD|A\.D\.)", dev)
    if m:
        y = int(m.group(1))
        if 1400 <= y <= 2035:
            return str(y), ""
    # Lifespan/bequest ranges ('1880-1926') are not publication years
    text = re.sub(r"\b\d{4}\s*[-\u2013\u2014]\s*\d{4}\b", " ", text)
    # 'Registered for Copyright under Act XXV. of 1867' — the statute year
    # is not the publication year
    text = "\n".join(
        re.sub(r"\b\d{4}\b", " ", ln)
        if re.search(r"\b(?:copyright|registered|act\s+[IVX]+)\b", ln, re.IGNORECASE)
        else ln
        for ln in text.splitlines())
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
