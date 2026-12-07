"""
03_preprocess_new.py — Preprocess NEW NOSS sentences only

Reads:   fyp_green_classifier/data/extracted/noss_extracted_new.csv
Writes:  fyp_green_classifier/data/preprocessed/sentences_refined_new.csv

Also deduplicates against existing sentences_labelled_v2.csv so no sentence
from the new batch duplicates what's already been labelled.
"""

import pandas as pd
import re
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
NEW_NOSS_FILE     = 'fyp_green_classifier/data/extracted/noss_extracted_new.csv'
EXISTING_LABELLED = 'fyp_green_classifier/data/labelled/sentences_labelled_v2.csv'
OUTPUT_FILE       = 'fyp_green_classifier/data/preprocessed/sentences_refined_new.csv'

import os
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


# ── Text cleaning (identical to 03_preprocess.py) ─────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''

    nav_patterns = [
        r'This new version of the portal.*?KESUMA\)',
        r'OLD\s*VERSION', r'Search MASCO Code or Job Title',
        r'Major Group\s+Structure\s+Job Category.*?Starting Basic Salary.*?\n',
        r'Major Group', r'Sub-Major Group', r'Minor Group', r'Unit Group',
        r'Minor Unit Group', r'MASCO CODE\s+[\d\-]+', r'Compare\s*\+?',
        r'\bTVET\b|\bSTEM\b|\bGREEN\b|\bGIG\b',
        r'RELATED COURSES.*', r'Claimable Course', r'e-Latih Online Course',
        r'Madani TVET Course', r'OUR ADDRESS.*', r'CONTACT US.*',
        r'Suggestion\s*/\s*Feedback', r'Kementerian Sumber Manusia.*',
        r'Bahagian Dasar.*', r'Aras \d+.*', r'Menara PERKESO.*',
        r'\d{5}\s+Putrajaya', r'HRD\s*Corp|HRDcorp|JPK',
        r'Job A\+.*?Feedback', r'Home\s+Introduction\s+Publications.*?Feedback',
        r'Enter job code or job title', r'Piawaian\s+Pengelasan.*?Occupations',
        r'A\+\s+A\s+A-', r'Classification Structure', r'MASCO Code\s*:.*',
    ]

    for pattern in nav_patterns:
        text = re.sub(pattern, ' ', text, flags=re.DOTALL | re.IGNORECASE)

    text = text.encode('ascii', 'ignore').decode('ascii')
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'[|\-]{3,}', ' ', text)
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip().lower()

    return text


# ── Sentence segmentation (identical to 03_preprocess.py) ────────────────────
def segment_sentences(doc_id, cu_code, section, source, raw_text) -> list:
    sentences = []

    if section in ('work_activities', 'performance_criteria'):
        parts = re.split(r'[•\n]|\s{3,}|(?<=[a-z])\s*\•\s*', raw_text)
    else:
        parts = sent_tokenize(raw_text)

    for part in parts:
        part       = part.strip()
        word_count = len(part.split())

        if word_count < 4:
            continue
        if re.match(r'^[\d\s\-:./]+$', part):
            continue

        sentences.append({
            'doc_id':        doc_id,
            'source':        source,
            'cu_code':       cu_code,
            'section':       section,
            'sentence_text': part,
            'word_count':    word_count,
        })

    return sentences


def run_preprocessing_new():
    print("=" * 60)
    print("STEP 3 (NEW) — PREPROCESSING for new NOSS sentences only")
    print("=" * 60)

    # Load new NOSS extraction
    if not os.path.exists(NEW_NOSS_FILE):
        print(f"\n[ERROR] File not found: {NEW_NOSS_FILE}")
        print("Run 02_extract_noss_new.py first.")
        return

    noss_new = pd.read_csv(NEW_NOSS_FILE)
    print(f"\n  New NOSS records loaded  : {len(noss_new)}")

    # Load existing labelled sentences for deduplication
    existing_sentences = set()
    if os.path.exists(EXISTING_LABELLED):
        existing_df = pd.read_csv(EXISTING_LABELLED)
        existing_sentences = set(existing_df['sentence_text'].str.lower().str.strip())
        print(f"  Existing labelled sents  : {len(existing_sentences)} (used for dedup)")
    else:
        print("  [INFO] No existing labelled file found — skipping dedup against existing.")

    # Process new records
    all_sentences    = []
    sentence_counter = 0

    for _, row in noss_new.iterrows():
        cleaned = clean_text(str(row['raw_text']))
        if not cleaned:
            continue

        sents = segment_sentences(
            doc_id   = str(row['doc_id']),
            cu_code  = str(row['cu_code']),
            section  = str(row['section']),
            source   = 'noss',
            raw_text = cleaned,
        )

        for s in sents:
            s['sentence_id'] = f"NEW_{sentence_counter:06d}"
            sentence_counter += 1
            all_sentences.append(s)

    df_new = pd.DataFrame(all_sentences)

    # Dedup within new batch
    before_internal_dedup = len(df_new)
    df_new = df_new.drop_duplicates(subset=['sentence_text'])
    internal_dupes = before_internal_dedup - len(df_new)

    # Dedup against existing labelled sentences
    before_external_dedup = len(df_new)
    df_new = df_new[
        ~df_new['sentence_text'].str.lower().str.strip().isin(existing_sentences)
    ]
    external_dupes = before_external_dedup - len(df_new)

    # Reorder columns
    df_new = df_new[['sentence_id', 'doc_id', 'source',
                     'cu_code', 'section', 'sentence_text', 'word_count']]

    df_new.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    print("\n" + "=" * 60)
    print("STEP 3 (NEW) COMPLETE")
    print("=" * 60)
    print(f"  Raw sentences found       : {sentence_counter}")
    print(f"  Internal duplicates removed  : {internal_dupes}")
    print(f"  Already-labelled duplicates  : {external_dupes}  ← safe, not re-added")
    print(f"  NEW unique sentences ready   : {len(df_new)}")
    print(f"\n  Section breakdown:")
    print(df_new['section'].value_counts().to_string())
    print(f"\n  Document breakdown:")
    print(df_new['doc_id'].value_counts().to_string())
    print(f"\n  Saved → {OUTPUT_FILE}")
    print(f"\n  Next: run 04_keyword_prelabel_new.py")


if __name__ == '__main__':
    run_preprocessing_new()
