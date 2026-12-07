"""
text_cleaning_utils.py — Single source of truth for sentence text cleaning

WHY THIS FILE EXISTS
────────────────────
Two systemic contamination patterns were found baked into the training data,
both originating at the NOSS extraction stage:

  1. NOSS profile/CU tables carry an RI%/TH% weightage column. When the
     extractor joins all trailing table cells into one content string, that
     weightage value gets glued onto the sentence text, e.g.:
        "validate water distribution system preliminary design 0% 0%"

  2. NOSS PDFs use a custom bullet glyph (•) that pdfplumber cannot map to
     Unicode, so it emits the literal string "(cid:127)" instead. This token
     appears MID-sentence, exactly where the original document had a bullet
     separating two distinct duties, e.g.:
        "carry out turbine start up (cid:127) carry out generator loading"

The audit confirmed 28.2% of the gold dataset was affected, concentrated in
GOV (58%) and the cleanest Energy-sector ENV documents.

The bug was previously half-patched in streamlit_app.py — but only for the CU
TITLE field, never the sentence content that actually gets classified. This
module centralises the fix so the OFFLINE extractors, the cleaning pass, and
the LIVE Streamlit app all clean text identically. That eliminates any
train/serve skew: text is cleaned the same way whether it is going into
training data or being classified live.

KEY DESIGN DECISION — (cid:NNN) is a SENTENCE BOUNDARY, not just noise
──────────────────────────────────────────────────────────────────────
Earlier we stripped (cid:127) by deleting it. That removed the visible
artifact but left multiple distinct duties fused into one over-long "sentence"
that then received a single ENV/GOV/NONE label — diluting the very signal the
model needs. Here we instead treat the glyph as the boundary marker it
originally was, and SPLIT on it. One corrupted 100-word run-on with 8 buried
duties becomes 8 cleanly-bounded sentences, each able to carry its own correct
label. This directly improves sentence-level label accuracy, which is exactly
the project's core objective.
"""

import re

# A NOSS weightage value: an integer immediately followed by '%'.
# Real prose almost never contains bare "NN%" tokens in these documents
# (verified: 98.7% of all '%' values in the corpus are multiples of 5, i.e.
# table weightages, not prose percentages).
_PCT_TOKEN = re.compile(r'\b\d+\s*%')

# Any pdfplumber font-decoding artifact: (cid:127), (cid:8226), etc.
_CID_TOKEN = re.compile(r'\(cid:\d+\)')

# Collapse any run of whitespace to a single space.
_WS = re.compile(r'\s+')

# Tidy a space that ended up sitting before punctuation after token removal.
_SPACE_BEFORE_PUNCT = re.compile(r'\s+([.,;:])')


def clean_cell(text) -> str:
    """
    Clean a single extracted table cell.

    Removes weightage tokens and (cid:NNN) artifacts, then normalises
    whitespace. This is the drop-in replacement for the old clean_cell()
    that only collapsed whitespace.

    NOTE: this does NOT split on (cid:) — splitting happens later, at the
    sentence level, via split_on_bullets(). Cell-level cleaning only removes
    the artifacts; boundary-splitting is a separate, deliberate step.
    """
    if not text:
        return ''
    text = str(text)
    text = _CID_TOKEN.sub(' ', text)        # drop font artifacts
    text = _PCT_TOKEN.sub(' ', text)        # drop weightage values
    text = text.replace('.=', '.').replace('=', ' ')   # stray '=' artifacts
    text = _WS.sub(' ', text)
    text = _SPACE_BEFORE_PUNCT.sub(r'\1', text)
    return text.strip()


def split_on_bullets(raw_content) -> list:
    """
    Split a raw extracted content string into separate sentences on the
    bullet-glyph boundary BEFORE the glyph is stripped.

    Use this on the RAW joined-cell content (which still contains the literal
    "(cid:NNN)" markers) to recover the original sentence boundaries. Each
    returned fragment is then individually passed through clean_cell().

    Returns a list of cleaned, non-empty fragments. If there are no bullet
    markers, returns a single-element list (the whole cleaned content), so
    callers can treat the output uniformly.
    """
    if not raw_content:
        return []
    raw = str(raw_content)
    # Split on the font-artifact bullet OR a literal bullet char if one survived.
    parts = re.split(r'\(cid:\d+\)|•', raw)
    cleaned = [clean_cell(p) for p in parts]
    return [c for c in cleaned if c]


# Quick self-test when run directly.
if __name__ == '__main__':
    samples = [
        "validate water distribution system preliminary design 0% 0%",
        "carry out turbine start up (cid:127) carry out generator loading 30% 0%",
        "assess raw water sample quality. 0% 0%",
        "the outcome of this cu is solar pv system designed with 0% 20%",
    ]
    print("clean_cell():")
    for s in samples:
        print(f"  IN : {s}")
        print(f"  OUT: {clean_cell(s)}\n")
    print("split_on_bullets() on the bullet example:")
    for frag in split_on_bullets("carry out turbine start up (cid:127) carry out generator loading 30% 0%"):
        print(f"  → {frag}")
