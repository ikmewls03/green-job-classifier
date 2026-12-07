import pandas as pd
import re
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Paths
EMASCO_FILE  = 'fyp_green_classifier/data/extracted/emasco_extracted.csv'
NOSS_FILE    = 'fyp_green_classifier/data/extracted/noss_extracted.csv'
OUTPUT_FILE  = 'fyp_green_classifier/data/preprocessed/sentences_refined.csv'


# ── STEP A: Text Cleaning ────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Cleans raw extracted text from a PDF.
    Removes navigation noise, symbols, and formatting artefacts.
    """
    if not isinstance(text, str):
        return ''

    nav_patterns = [
        # ── New format noise (page 1) ──────────────────────────
        r'This new version of the portal.*?KESUMA\)',
        r'OLD\s*VERSION',
        r'Search MASCO Code or Job Title',
        r'Major Group\s+Structure\s+Job Category.*?Starting Basic Salary.*?\n',
        r'Major Group',
        r'Sub-Major Group',
        r'Minor Group',
        r'Unit Group',
        r'Minor Unit Group',
        r'MASCO CODE\s+[\d\-]+',
        r'Compare\s*\+?',
        r'\bTVET\b|\bSTEM\b|\bGREEN\b|\bGIG\b',

        # ── New format noise (page 3) ──────────────────────────
        r'RELATED COURSES.*',
        r'Claimable Course',
        r'e-Latih Online Course',
        r'Madani TVET Course',
        r'OUR ADDRESS.*',
        r'CONTACT US.*',
        r'Suggestion\s*/\s*Feedback',
        r'Kementerian Sumber Manusia.*',
        r'Bahagian Dasar.*',
        r'Aras \d+.*',
        r'Menara PERKESO.*',
        r'\d{5}\s+Putrajaya',
        r'HRD\s*Corp|HRDcorp|JPK',

        # ── Old format noise (safety fallback) ─────────────────
        r'Job A\+.*?Feedback',
        r'Home\s+Introduction\s+Publications.*?Feedback',
        r'Enter job code or job title',
        r'Piawaian\s+Pengelasan.*?Occupations',
        r'A\+\s+A\s+A-',
        r'Classification Structure',
        r'MASCO Code\s*:.*',
    ]

    for pattern in nav_patterns:
        text = re.sub(pattern, ' ', text, flags=re.DOTALL | re.IGNORECASE)

    # Remove non-ASCII characters (OCR garbage, box-drawing characters)
    text = text.encode('ascii', 'ignore').decode('ascii')

    # Remove standalone page numbers (a line with only digits)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # Remove table border characters
    text = re.sub(r'[|\-]{3,}', ' ', text)

    # Fix hyphenated line breaks: "sustain-\nable" → "sustainable"
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

    # Collapse all whitespace (spaces, tabs, newlines) into single space
    text = re.sub(r'\s+', ' ', text)

    # Strip leading/trailing whitespace
    text = text.strip()

    # Lowercase everything
    text = text.lower()

    return text


# ── STEP B: Sentence Segmentation ───────────────────────────────────────

def segment_sentences(doc_id: str, cu_code: str,
                      section: str, source: str,
                      raw_text: str) -> list:
    """
    Splits a block of cleaned text into individual sentences.

    Two strategies:
    - NOSS work_activities / performance_criteria → split on bullet markers
      because these are competency statements, not grammatical sentences.
    - Everything else → NLTK sent_tokenize for proper sentence splitting.
    """
    sentences = []

    if section in ('work_activities', 'performance_criteria'):
        # Strategy 1: Bullet-point splitter for NOSS structured content
        parts = re.split(r'[•\n]|\s{3,}|(?<=[a-z])\s*\•\s*', raw_text)
    else:
        # Strategy 2: NLTK punkt tokenizer for prose paragraphs
        parts = sent_tokenize(raw_text)

    for part in parts:
        part = part.strip()

        # Skip fragments that are too short to be meaningful
        word_count = len(part.split())
        if word_count < 4:
            continue

        # Skip lines that are purely numeric or codes
        if re.match(r'^[\d\s\-:./]+$', part):
            continue

        sentences.append({
            'doc_id'       : doc_id,
            'source'       : source,
            'cu_code'      : cu_code,
            'section'      : section,
            'sentence_text': part,
            'word_count'   : word_count
        })

    return sentences


# ── STEP C: Main Pipeline ────────────────────────────────────────────────

def run_preprocessing():

    # Load both extracted CSVs
    print("Loading extracted CSVs...")
    emasco_df = pd.read_csv(EMASCO_FILE)
    noss_df   = pd.read_csv(NOSS_FILE)

    # Standardise eMASCO columns to match NOSS structure
    emasco_df['doc_id']   = emasco_df['job_id']
    emasco_df['cu_code']  = emasco_df['job_id']
    emasco_df['cu_title'] = ''

    # Select only the columns we need from each
    emasco_clean = emasco_df[['doc_id', 'source', 'cu_code', 'section', 'raw_text']]
    noss_clean   = noss_df[['doc_id', 'source', 'cu_code', 'section', 'raw_text']]

    # Combine both into one dataframe
    combined = pd.concat([emasco_clean, noss_clean], ignore_index=True)
    print(f"Total raw records to process: {len(combined)}")

    # Process each record
    all_sentences = []
    sentence_counter = 0

    for _, row in combined.iterrows():
        cleaned = clean_text(str(row['raw_text']))
        if not cleaned:
            continue

        sents = segment_sentences(
            doc_id   = str(row['doc_id']),
            cu_code  = str(row['cu_code']),
            section  = str(row['section']),
            source   = str(row['source']),
            raw_text = cleaned
        )

        for s in sents:
            s['sentence_id'] = f"S{sentence_counter:06d}"
            sentence_counter += 1
            all_sentences.append(s)

    # Build output dataframe
    df_out = pd.DataFrame(all_sentences)

    # Remove exact duplicate sentences
    before_dedup = len(df_out)
    df_out = df_out.drop_duplicates(subset=['sentence_text'])
    after_dedup = len(df_out)

    # Reorder columns
    df_out = df_out[['sentence_id', 'doc_id', 'source',
                     'cu_code', 'section', 'sentence_text', 'word_count']]

    # Save
    df_out.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    # Summary
    print(f"\n--- PREPROCESSING COMPLETE ---")
    print(f"Total sentences    : {len(df_out)}")
    print(f"Duplicates removed : {before_dedup - after_dedup}")
    print(f"\nBy source:")
    print(df_out['source'].value_counts().to_string())
    print(f"\nBy section:")
    print(df_out['section'].value_counts().to_string())
    print(f"\nWord count stats:")
    print(df_out['word_count'].describe().round(1).to_string())
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == '__main__':
    run_preprocessing()