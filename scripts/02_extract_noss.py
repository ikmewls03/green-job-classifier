import pdfplumber
import pandas as pd
import os
import re

# Paths
RAW_DIR = 'fyp_green_classifier/data/raw/noss/'
OUTPUT_FILE = 'fyp_green_classifier/data/extracted/noss_extracted.csv'


def clean_cell(text) -> str:
    """Clean a single table cell — remove line breaks and extra spaces."""
    if not text:
        return ''
    text = str(text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def detect_section(cell_text: str) -> str:
    """
    Identify which NOSS section a table row belongs to
    based on the content of the first cell.
    """
    cell_upper = cell_text.upper()

    if 'CU DESCRIPTOR' in cell_upper or 'DESCRIPTOR' in cell_upper:
        return 'descriptor'
    elif 'WORK ACTIVITIES' in cell_upper:
        return 'work_activities'
    elif 'PERFORMANCE CRITERIA' in cell_upper:
        return 'performance_criteria'
    elif 'CU TITLE' in cell_upper:
        return 'cu_title'
    elif 'CU CODE' in cell_upper:
        return 'cu_code'
    else:
        return None


def extract_one_noss(pdf_path: str, doc_id: str) -> list:
    """
    Extracts all CU sections from one NOSS PDF.
    Returns a list of dicts, one per detected section per CU.

    FIX (2025): NOSS tables use merged cells in column 1.
    pdfplumber returns continuation rows with an empty/None first cell.
    The original code did `if section is None: continue` which silently
    dropped all continuation rows after the first row of each section.
    Fix: track current_section so continuation rows inherit the correct
    section label and their content is appended instead of lost.
    """
    records = []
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

                        # Clean all cells in the row
                        cleaned_row = [clean_cell(cell) for cell in row]

                        # Skip completely empty rows
                        if not any(cleaned_row):
                            continue

                        first_cell = cleaned_row[0]
                        section = detect_section(first_cell)

                        # ── CONTINUATION ROW HANDLING (the fix) ──────────────
                        if section is None:
                            if not first_cell.strip() and current_section in (
                                'work_activities', 'performance_criteria', 'descriptor'
                            ):
                                section = current_section
                            else:
                                current_section = None
                                continue
                        else:
                            current_section = section
                        # ─────────────────────────────────────────────────────

                        # Join all non-empty cells after the first as the content
                        content = ' '.join([c for c in cleaned_row[1:] if c])

                        # Track current CU code and title
                        if section == 'cu_code' and content:
                            current_cu_code  = content
                            current_section  = None
                            continue

                        if section == 'cu_title' and content:
                            current_cu_title = content
                            current_section  = None
                            continue

                        # Save descriptor, work_activities, performance_criteria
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


def run_noss_extraction():
    all_records = []
    pdf_files = [f for f in os.listdir(RAW_DIR) if f.endswith('.pdf')]
    total = len(pdf_files)

    print(f"Found {total} NOSS PDFs. Starting extraction...\n")

    for i, filename in enumerate(sorted(pdf_files), start=1):
        doc_id = filename.replace('.pdf', '')
        path = os.path.join(RAW_DIR, filename)

        records = extract_one_noss(path, doc_id)
        all_records.extend(records)

        print(f"[{i}/{total}] {filename} → {len(records)} section(s) extracted")

    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    print(f"\n--- EXTRACTION COMPLETE ---")
    print(f"Total records : {len(df)}")
    print(f"Unique docs   : {df['doc_id'].nunique()}")
    print(f"\nSection breakdown:")
    print(df['section'].value_counts())
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == '__main__':
    run_noss_extraction()