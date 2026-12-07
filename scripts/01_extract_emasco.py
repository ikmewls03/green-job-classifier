import pdfplumber
import pytesseract
import pandas as pd
import os
import re

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Paths
RAW_DIR     = 'fyp_green_classifier/data/raw/emasco/'
OUTPUT_FILE = 'fyp_green_classifier/data/extracted/emasco_extracted.csv'


def extract_description_and_tasks(page_text: str) -> dict:
    """
    From page 2 text, extracts two sections separately:
    1. Description — the prose paragraph describing the job
    2. Tasks       — the bullet point list of job tasks

    Cuts off at 'MSIC' which marks the start of the code tables.
    Returns dict with keys: 'description', 'tasks'
    """
    # Cut off everything from MSIC onwards (NOSS/NEC tabs and below)
    msic_match = re.search(r'\bMSIC\b', page_text, re.IGNORECASE)
    if msic_match:
        page_text = page_text[:msic_match.start()]

    # Also cut off SKILLS section if it appears on this page
    skills_match = re.search(r'\bSKILLS\b', page_text, re.IGNORECASE)
    if skills_match:
        page_text = page_text[:skills_match.start()]

    # Split on TASKS header to separate description from tasks
    tasks_match = re.search(r'\bTASKS\b', page_text, re.IGNORECASE)

    if tasks_match:
        description_text = page_text[:tasks_match.start()].strip()
        tasks_text       = page_text[tasks_match.end():].strip()
    else:
        # If no TASKS header found, treat everything as description
        description_text = page_text.strip()
        tasks_text       = ''

    return {
        'description': description_text,
        'tasks'      : tasks_text
    }


def extract_one_emasco(pdf_path: str, job_id: str) -> list:
    """
    Extracts only Description and Tasks from an eMASCO PDF.
    - Page 1: skipped (navigation noise)
    - Page 2: description + tasks extracted
    - Page 3: skipped (skills + related courses noise)
    Returns a list of dicts, one per section found.
    """
    records = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            # Only process page 2 (index 1)
            # Page 1 (index 0) = navigation header → skip
            # Page 3 (index 2) = skills/courses    → skip
            target_pages = [1]  # zero-indexed, so page 2

            for page_idx in target_pages:
                if page_idx >= len(pdf.pages):
                    continue

                page = pdf.pages[page_idx]

                # Try native text extraction first
                text = page.extract_text()

                if not text or len(text.strip()) < 50:
                    # Fall back to OCR
                    img  = page.to_image(resolution=300).original
                    text = pytesseract.image_to_string(img, lang='eng')

                if not text or len(text.strip()) < 20:
                    continue

                # Extract description and tasks separately
                sections = extract_description_and_tasks(text)

                for section_name, section_text in sections.items():
                    if section_text and len(section_text.strip()) > 20:
                        records.append({
                            'job_id'            : job_id,
                            'source'            : 'emasco',
                            'page'              : page_idx + 1,
                            'cu_code'           : job_id,
                            'section'           : section_name,
                            'extraction_method' : 'native',
                            'raw_text'          : section_text.strip()
                        })

    except Exception as e:
        print(f"  [ERROR] {job_id}: {e}")

    return records


def run_emasco_extraction():
    all_records = []
    pdf_files   = [f for f in os.listdir(RAW_DIR) if f.endswith('.pdf')]
    total       = len(pdf_files)

    print(f"Found {total} eMASCO PDFs. Starting extraction...\n")
    print(f"Extracting: Description + Tasks sections only\n")

    for i, filename in enumerate(sorted(pdf_files), start=1):
        job_id = filename.replace('.pdf', '')
        path   = os.path.join(RAW_DIR, filename)

        records = extract_one_emasco(path, job_id)
        all_records.extend(records)

        sections_found = [r['section'] for r in records]
        print(f"[{i}/{total}] {filename} → {sections_found}")

    # Save to CSV
    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    print(f"\n--- EXTRACTION COMPLETE ---")
    print(f"Total records  : {len(df)}")
    print(f"Unique PDFs    : {df['job_id'].nunique()}")
    print(f"\nSection breakdown:")
    print(df['section'].value_counts().to_string())
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == '__main__':
    run_emasco_extraction()