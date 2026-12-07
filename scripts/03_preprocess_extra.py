"""
03_preprocess_extra.py — Preprocess EXTRA sentences from BOTH NOSS batches

PURPOSE:
    After applying the extraction fix (current_section tracker in 02_extract_*.py),
    both NOSS extracted CSVs now contain MORE records than before — the previously-
    missed continuation rows (2nd/3rd work activities, 2nd/3rd performance criteria).

    This script finds ONLY those new sentences that do not already exist in the
    current gold label file (sentences_labelled_v3_aug2.csv).

    It reads BOTH re-extracted CSVs together in one pass so you get a single
    combined output file ready for pre-labelling.

INPUTS:
    fyp_green_classifier/data/extracted/noss_extracted.csv       ← re-run 02_extract_noss.py first
    fyp_green_classifier/data/extracted/noss_extracted_new.csv   ← re-run 02_extract_noss_new.py first
    fyp_green_classifier/data/labelled/sentences_labelled_v3_aug2.csv  ← DO NOT MODIFY THIS

OUTPUT:
    fyp_green_classifier/data/preprocessed/sentences_refined_extra.csv

WHY NOT REUSE 03_preprocess.py / 03_preprocess_new.py:
    - Those scripts dedup against sentences_labelled_v2.csv (1,089 sentences).
    - We must dedup against sentences_labelled_v3_aug2.csv (2,448 sentences) to
      avoid re-labelling sentences already in the training data (including augmented ones).
    - Combining both batches in one script avoids duplicate management between two runs.

NEXT STEP:
    Run 04_keyword_prelabel_extra.py on the output of this script.
"""

import pandas as pd
import re
import os
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
NOSS_ORIGINAL_FILE  = 'fyp_green_classifier/data/extracted/noss_extracted.csv'
NOSS_NEW_FILE       = 'fyp_green_classifier/data/extracted/noss_extracted_new.csv'
GOLD_LABELS_FILE    = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug2.csv'
OUTPUT_FILE         = 'fyp_green_classifier/data/preprocessed/sentences_refined_extra.csv'

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


# ── Text cleaning (identical to existing preprocess scripts) ──────────────────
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


# ── Sentence segmentation (identical to existing preprocess scripts) ──────────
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


def run_preprocessing_extra():
    print("=" * 65)
    print("STAGE 3 (EXTRA) — Preprocess extra sentences from both NOSS batches")
    print("=" * 65)

    # ── Load both re-extracted CSVs ───────────────────────────────────────────
    missing = []
    for f in [NOSS_ORIGINAL_FILE, NOSS_NEW_FILE, GOLD_LABELS_FILE]:
        if not os.path.exists(f):
            missing.append(f)
    if missing:
        print("\n[ERROR] Missing required files:")
        for f in missing:
            print(f"  - {f}")
        print("\nMake sure you have:")
        print("  1. Re-run 02_extract_noss.py (fixed version)")
        print("  2. Re-run 02_extract_noss_new.py (fixed version)")
        return

    df_orig = pd.read_csv(NOSS_ORIGINAL_FILE)
    df_new  = pd.read_csv(NOSS_NEW_FILE)
    df_gold = pd.read_csv(GOLD_LABELS_FILE)

    print(f"\n  Original NOSS records loaded : {len(df_orig):>5}  ({df_orig['doc_id'].nunique()} docs)")
    print(f"  New NOSS records loaded      : {len(df_new):>5}  ({df_new['doc_id'].nunique()} docs)")
    print(f"  Gold labels loaded           : {len(df_gold):>5}  (dedup reference)")

    # ── Build dedup set from current gold labels ──────────────────────────────
    # Dedup against sentence_text (lowercased and stripped).
    # v3_aug2 contains both real and EDA-augmented sentences.
    # Augmented sentences won't appear in new extraction anyway,
    # but real sentences must not be re-added.
    gold_sentences = set(df_gold['sentence_text'].str.lower().str.strip())
    print(f"\n  Dedup reference set size     : {len(gold_sentences):>5} unique sentences")

    # ── Combine both batches ──────────────────────────────────────────────────
    combined = pd.concat([df_orig, df_new], ignore_index=True)
    print(f"\n  Combined records to process  : {len(combined)}")

    # ── Process each record ───────────────────────────────────────────────────
    all_sentences    = []
    sentence_counter = 0

    for _, row in combined.iterrows():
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
            s['sentence_id'] = f"EXTRA_{sentence_counter:06d}"
            sentence_counter += 1
            all_sentences.append(s)

    df_extra = pd.DataFrame(all_sentences)
    raw_count = len(df_extra)

    # ── Dedup within new batch ────────────────────────────────────────────────
    df_extra = df_extra.drop_duplicates(subset=['sentence_text'])
    internal_dupes = raw_count - len(df_extra)

    # ── Dedup against existing gold labels ────────────────────────────────────
    before_external = len(df_extra)
    df_extra = df_extra[
        ~df_extra['sentence_text'].str.lower().str.strip().isin(gold_sentences)
    ]
    external_dupes = before_external - len(df_extra)

    # ── Reorder columns ───────────────────────────────────────────────────────
    df_extra = df_extra[['sentence_id', 'doc_id', 'source',
                          'cu_code', 'section', 'sentence_text', 'word_count']]

    df_extra.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("STAGE 3 (EXTRA) COMPLETE")
    print("=" * 65)
    print(f"\n  Raw sentences found          : {sentence_counter:>5}")
    print(f"  Internal duplicates removed  : {internal_dupes:>5}")
    print(f"  Already in gold labels       : {external_dupes:>5}  ← correctly excluded")
    print(f"  NEW unique sentences         : {len(df_extra):>5}  ← these need labelling")
    print(f"\n  Section breakdown of new sentences:")
    print(df_extra['section'].value_counts().to_string())
    print(f"\n  Document breakdown:")
    print(df_extra.groupby('doc_id')['section'].count().sort_values(ascending=False).to_string())
    print(f"\n  Word count stats:")
    print(df_extra['word_count'].describe().round(1).to_string())
    print(f"\n  Saved → {OUTPUT_FILE}")
    print(f"\n  NEXT: run 04_keyword_prelabel_extra.py")


if __name__ == '__main__':
    run_preprocessing_extra()
