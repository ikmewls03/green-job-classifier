"""
02_extract_noss_new.py — Extract NEW NOSS documents only

FIX (2025): New NOSS PDFs use MALAY headers, not English.
    Old headers (original 20 PDFs)  →  New headers (21 new PDFs)
    ─────────────────────────────────────────────────────────────
    CU DESCRIPTOR / DESCRIPTOR      →  PENERANGAN CU
    WORK ACTIVITIES                 →  AKTIVITI KERJA   (may be split "AKTIVITI\nKERJA")
    PERFORMANCE CRITERIA            →  KRITERIA PRESTASI (may be split "KRITERIA\nPRESTASI")
    CU TITLE                        →  TAJUK CU
    CU CODE                         →  KOD CU

detect_section() now handles BOTH languages so this script works for
either old or new PDFs without changes.

Safe to run without touching existing labelled data.
Put new NOSS PDFs in: fyp_green_classifier/data/raw/noss_new/
Output goes to:        fyp_green_classifier/data/extracted/noss_extracted_new.csv

This script also cross-checks against already-extracted doc IDs to prevent
duplicate entries if a PDF was accidentally placed in both folders.
"""

import pdfplumber
import pandas as pd
import os
import re

# ── Paths — only change these two lines if your folder structure differs ──────
NEW_PDF_DIR      = 'fyp_green_classifier/data/raw/noss_new/'
OUTPUT_FILE      = 'fyp_green_classifier/data/extracted/noss_extracted_new.csv'
EXISTING_EXTRACT = 'fyp_green_classifier/data/extracted/noss_extracted.csv'   # for duplicate check

os.makedirs(NEW_PDF_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


def clean_cell(text) -> str:
    """Clean a single table cell — remove line breaks and extra spaces."""
    if not text:
        return ''
    text = str(text)
    text = re.sub(r'\s+', ' ', text)   # collapses \n, \t, multiple spaces → single space
    return text.strip()


def detect_section(cell_text: str) -> str:
    """
    Identify which NOSS section a table row belongs to,
    based on the content of the first cell.

    Handles BOTH languages:
      English (original 20 PDFs)  │  Malay (21 new PDFs)
      ──────────────────────────  │  ────────────────────
      CU DESCRIPTOR / DESCRIPTOR  │  PENERANGAN CU
      WORK ACTIVITIES             │  AKTIVITI KERJA
      PERFORMANCE CRITERIA        │  KRITERIA PRESTASI
      CU TITLE                    │  TAJUK CU
      CU CODE                     │  KOD CU

    Note: pdfplumber collapses "AKTIVITI\\nKERJA" → "AKTIVITI KERJA"
    after clean_cell(), so we match on the collapsed form.
    """
    cell_upper = cell_text.upper().strip()

    # ── descriptor (English + Malay) ─────────────────────────────────────────
    if ('CU DESCRIPTOR' in cell_upper
            or 'DESCRIPTOR' in cell_upper
            or 'PENERANGAN CU' in cell_upper):
        return 'descriptor'

    # ── work_activities (English + Malay) ────────────────────────────────────
    elif ('WORK ACTIVITIES' in cell_upper
          or 'AKTIVITI KERJA' in cell_upper
          or cell_upper.startswith('AKTIVITI')):   # catches "AKTIVITI\nKERJA" residuals
        return 'work_activities'

    # ── performance_criteria (English + Malay) ───────────────────────────────
    elif ('PERFORMANCE CRITERIA' in cell_upper
          or 'KRITERIA PRESTASI' in cell_upper
          or cell_upper.startswith('KRITERIA')):   # catches "KRITERIA\nPRESTASI" residuals
        return 'performance_criteria'

    # ── cu_title (English + Malay) ───────────────────────────────────────────
    elif 'CU TITLE' in cell_upper or 'TAJUK CU' in cell_upper:
        return 'cu_title'

    # ── cu_code (English + Malay) ────────────────────────────────────────────
    elif 'CU CODE' in cell_upper or 'KOD CU' in cell_upper:
        return 'cu_code'

    else:
        return None


def extract_one_noss(pdf_path: str, doc_id: str) -> list:
    """
    Extracts all CU sections from one NOSS PDF.
    Works for both English-header and Malay-header PDFs.
    Returns a list of dicts, one per detected section content block.

    FIX (2025): NOSS tables use merged cells in column 1.
    pdfplumber returns continuation rows with an empty/None first cell.
    The original code did `if section is None: continue` which silently
    dropped all continuation rows after the first row of each section.
    Fix: track current_section so continuation rows inherit the correct
    section label and their content is appended instead of lost.
    """
    records          = []
    current_cu_code  = 'UNKNOWN'
    current_cu_title = ''
    current_section  = None   # ← NEW: tracks last seen section header

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                if not tables:
                    continue

                for table in tables:
                    for row in table:
                        if not row:
                            continue

                        # Clean every cell in the row
                        cleaned_row = [clean_cell(cell) for cell in row]

                        # Skip rows where every cell is empty
                        if not any(cleaned_row):
                            continue

                        first_cell = cleaned_row[0]
                        section    = detect_section(first_cell)

                        # ── CONTINUATION ROW HANDLING (the fix) ──────────────
                        # If detect_section returns None AND first cell is blank,
                        # this is a continuation row for the current section
                        # (pdfplumber represents merged NOSS table cells this way).
                        # Re-use current_section instead of skipping the row.
                        if section is None:
                            if not first_cell.strip() and current_section in (
                                'work_activities', 'performance_criteria', 'descriptor'
                            ):
                                section = current_section   # inherit from last header
                            else:
                                current_section = None      # genuine unknown row → reset
                                continue
                        else:
                            current_section = section       # update tracker on new header
                        # ─────────────────────────────────────────────────────

                        # Join all non-empty cells after the first as the content
                        content = ' '.join([c for c in cleaned_row[1:] if c])

                        # Track current CU code
                        if section == 'cu_code' and content:
                            current_cu_code  = content
                            current_section  = None   # reset: CU code isn't a content section
                            continue

                        # Track current CU title
                        if section == 'cu_title' and content:
                            current_cu_title = content
                            current_section  = None   # reset: CU title isn't a content section
                            continue

                        # Save the three content section types
                        if section in ('descriptor', 'work_activities', 'performance_criteria'):
                            if content:
                                records.append({
                                    'doc_id':   doc_id,
                                    'source':   'noss',
                                    'cu_code':  current_cu_code,
                                    'cu_title': current_cu_title,
                                    'section':  section,
                                    'raw_text': content
                                })

    except Exception as e:
        print(f"  [ERROR] {doc_id}: {e}")

    return records


def run_noss_extraction_new():
    print("=" * 60)
    print("STEP 2 (NEW) — NOSS EXTRACTION for new documents only")
    print("=" * 60)
    print("Bilingual header support: English + Malay (PENERANGAN CU,")
    print("AKTIVITI KERJA, KRITERIA PRESTASI, TAJUK CU, KOD CU)")

    # Load existing extracted doc_ids to skip duplicates
    existing_doc_ids = set()
    if os.path.exists(EXISTING_EXTRACT):
        existing_df = pd.read_csv(EXISTING_EXTRACT)
        existing_doc_ids = set(existing_df['doc_id'].unique())
        print(f"\nExisting extracted doc IDs loaded: {len(existing_doc_ids)} documents")
    else:
        print("\n[INFO] No existing extraction file found — processing all PDFs in new folder.")

    # Get new PDFs
    if not os.path.exists(NEW_PDF_DIR):
        print(f"\n[ERROR] Folder not found: {NEW_PDF_DIR}")
        print("Create the folder and add your new NOSS PDFs there.")
        return

    pdf_files = sorted([f for f in os.listdir(NEW_PDF_DIR) if f.endswith('.pdf')])
    if not pdf_files:
        print(f"\n[ERROR] No PDF files found in {NEW_PDF_DIR}")
        return

    print(f"\nFound {len(pdf_files)} PDF(s) in {NEW_PDF_DIR}\n")

    all_records = []
    skipped     = []
    zero_extract = []

    for i, filename in enumerate(pdf_files, 1):
        doc_id = filename.replace('.pdf', '')

        if doc_id in existing_doc_ids:
            print(f"  [{i:>2}/{len(pdf_files)}] SKIPPED (already extracted): {filename}")
            skipped.append(filename)
            continue

        path    = os.path.join(NEW_PDF_DIR, filename)
        records = extract_one_noss(path, doc_id)
        all_records.extend(records)

        if len(records) == 0:
            zero_extract.append(filename)
            print(f"  [{i:>2}/{len(pdf_files)}] {filename} → ⚠ 0 sections (check PDF)")
        else:
            section_summary = {}
            for r in records:
                section_summary[r['section']] = section_summary.get(r['section'], 0) + 1
            summary_str = ', '.join(f"{k}={v}" for k, v in section_summary.items())
            print(f"  [{i:>2}/{len(pdf_files)}] {filename} → {len(records)} sections ({summary_str})")

    if not all_records:
        print("\n[WARNING] No new records extracted.")
        if zero_extract:
            print("The following PDFs returned 0 sections:")
            for f in zero_extract:
                print(f"  - {f}")
            print("\nPossible causes:")
            print("  1. PDF uses a different table structure — run 00_diagnose_noss_new.py again")
            print("  2. PDF is scanned/image-based (no extractable text)")
            print("  3. PDF uses a completely different layout")
        return

    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    print("\n" + "=" * 60)
    print("STEP 2 (NEW) COMPLETE")
    print("=" * 60)
    print(f"  New documents processed : {df['doc_id'].nunique()}")
    print(f"  Documents skipped       : {len(skipped)}")
    if zero_extract:
        print(f"  Documents with 0 extract: {len(zero_extract)} ← investigate these")
        for f in zero_extract:
            print(f"    - {f}")
    print(f"  Total records extracted : {len(df)}")
    print(f"\n  Section breakdown:")
    print(df['section'].value_counts().to_string())
    print(f"\n  Document breakdown:")
    print(df.groupby('doc_id')['section'].count().to_string())
    print(f"\n  Saved → {OUTPUT_FILE}")
    print(f"\n  Next: run 03_preprocess_new.py")


if __name__ == '__main__':
    run_noss_extraction_new()
