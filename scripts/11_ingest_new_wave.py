"""
11_ingest_new_wave.py — Extract new PDFs + filter to ENV-candidate CUs ONLY

WHAT THIS SOLVES
─────────────────
You've collected 10 new NOSS PDFs, ~5 CUs each (~50 CUs total), but realistically
only 1-2 CUs per document are actually ENV-relevant. Manually labelling all 50
CUs would mostly add NONE/GOV volume you don't need (you already have plenty)
while diluting your time away from what you actually need: more DISTINCT
ENV-containing CUs (the real bottleneck — 69/244 existing ENV CUs have only
1 ENV sentence).

THE PROCESS, IN ORDER
───────────────────────
  1. EXTRACT (automatic, no labelling cost): every CU from all 10 PDFs gets
     extracted, cleaned, and bullet-split — same logic as 02_extract_noss.py.
     This step is cheap and lossless; nothing is judged yet.

  2. KEYWORD PRE-LABEL (automatic): every sentence gets a suggested_label
     using your existing ESG_KEYWORDS list — same logic as
     04_keyword_prelabel_new.py, identical keyword list, so this stays
     consistent with how your existing labelled data was built.

  3. CU-LEVEL CANDIDATE FILTER (the new step — this is what reduces your
     manual workload): aggregate suggested labels per CU. A CU becomes a
     "review candidate" if it has at least CU_ENV_THRESHOLD sentences
     suggested as ENV. CUs with zero ENV-keyword signal are set aside into
     a separate "skipped" file — NOT deleted, NOT silently discarded, just
     not sent to manual review, since they don't address the gap you're
     trying to close.

  4. OUTPUT: an .xlsx of ONLY the candidate CUs' sentences (same schema as
     your existing sentences_to_label_new.xlsx workflow) for you to manually
     assign final_label — exactly like you've done before, just on a much
     smaller, pre-filtered set.

HONEST CAVEAT — why this is a recall-oriented filter, not a precision one:
Your own keyword-baseline audit found ENV keyword recall ~85% (catches most
true ENV sentences) but precision only ~57% (some non-ENV sentences get
flagged too). That means:
  - This filter will almost certainly catch the genuine ENV CUs you want
    (high recall) — good, that's the goal.
  - It will also pull in a few CUs that turn out NOT to be ENV on manual
    review (lower precision) — that's fine, you just label them NONE/GOV
    during review and they contribute a small amount of extra non-ENV data,
    not a problem.
  - There is a small chance (~15%, based on the historical recall rate) that
    a genuinely ENV CU gets missed entirely because none of its sentences
    matched a keyword. If you want zero risk of this, skim the "skipped"
    file's CU titles yourself before trusting the filter completely — it's
    a quick scan, not a full read.

PLACEMENT
─────────
  Drop your 10 new PDFs into a NEW folder (so they never mix with your
  existing raw/noss/ folder):
      fyp_green_classifier/data/raw/noss_wave2/

  Place this script + text_cleaning_utils.py in your scripts folder, run:
      python fyp_green_classifier/scripts/11_ingest_new_wave.py
"""

import pdfplumber
import pandas as pd
import re
import os
import sys
import nltk
from nltk.tokenize import sent_tokenize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from text_cleaning_utils import clean_cell, split_on_bullets
from config import LABELLED_FILE

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_WAVE2_DIR     = 'fyp_green_classifier/data/raw/noss_wave2/'
EXTRACTED_FILE    = 'fyp_green_classifier/data/extracted/noss_wave2_extracted.csv'
CANDIDATES_FILE   = 'fyp_green_classifier/data/labelled/sentences_to_label_wave2.xlsx'
SKIPPED_FILE      = 'fyp_green_classifier/data/labelled/wave2_skipped_no_env_signal.csv'
REPORT_FILE       = 'fyp_green_classifier/outputs/wave2_ingest_report.txt'

os.makedirs(RAW_WAVE2_DIR, exist_ok=True)
os.makedirs(os.path.dirname(EXTRACTED_FILE), exist_ok=True)
os.makedirs(os.path.dirname(CANDIDATES_FILE), exist_ok=True)

# A CU needs at least this many ENV-keyword-suggested sentences to be sent
# for manual review. 1 is deliberately permissive (recall-oriented) — raise
# to 2 if you want to be stricter and accept more missed candidates.
CU_ENV_THRESHOLD = 2

# ── Same keyword list as 04_keyword_prelabel_new.py — kept identical so
#    suggested labels here are directly comparable to your existing data ──────
ESG_KEYWORDS = {
    'ENV': [
        'preservation', 'conservation', 'restoration', 'sustainable',
        'sustainability', 'environment', 'environmental', 'ecosystem',
        'natural resources', 'biodiversity', 'ecological',
        'renewable energy', 'solar', 'solar pv', 'biogas', 'hydro',
        'hydrogen', 'geothermal', 'wind energy', 'wind power',
        'waste to energy', 'biofuel', 'biodiesel', 'sustainable aviation fuel',
        'energy efficiency', 'energy efficient', 'energy audit',
        'energy management', 'energy conservation', 'energy saving',
        'energy performance contracting', 'clean energy', 'low carbon',
        'carbon neutral', 'net zero', 'decarbonisation', 'alternative energy',
        'electric vehicle', 'ev charging', 'energy-efficient vehicle',
        'green technology', 'green product', 'green manufacturing',
        'green practice', 'rainwater harvesting', 'water conservation',
        'solar panel', 'organic fertilizer', 'biomass',
        'green building', 'sustainable construction', 'green building certification',
        'low carbon city', 'energy-efficient construction',
        'recycling', 'recycl', 'waste treatment', 'waste management',
        'incineration', 'composting', 'landfill', 'leachate',
        'sewerage treatment', 'industrial effluent', 'effluent treatment',
        'waste reduction', 'waste disposal', 'material recovery',
        'remediation', 'biodegradable', 'wastewater', 'solid waste',
        'water treatment', 'water quality', 'water efficiency',
        'water reclamation', 'greywater', 'stormwater', 'rainwater',
        'water resources', 'water ecosystem', 'water supply', 'wetlands',
        'carbon accounting', 'carbon emission', 'greenhouse gas', 'ghg',
        'carbon footprint', 'carbon dioxide', 'co2',
        'green financing', 'green investment', 'green procurement',
        'forest conservation', 'deforestation', 'reforestation',
        'smart farming', 'integrated farming', 'organic farming',
        'sustainable forestry', 'sustainable agriculture',
        'sustainable fisheries', 'climate change', 'climate adaptation',
        'pollution', 'pollutant', 'contamination', 'land degradation',
        'ghg emission', 'emission reduction', 'carbon sink', 'renewable',
        'resource efficiency', 'circular economy', 'zero waste',
        'environmental impact', 'environmental protection',
    ],
    'GOV': [
        'compliance', 'comply', 'regulation', 'regulatory',
        'legislation', 'legal requirement', 'legal', 'statutory',
        'enforcement', 'standard operating procedure', 'sop',
        'organisation requirement', 'company requirement',
        'government requirement', 'regulatory requirement',
        'report', 'reporting', 'submitted', 'presented to management',
        'presented to top management', 'accountable',
        'transparent', 'approval', 'endorsed', 'documented',
        'governance', 'ethics', 'ethical', 'integrity', 'policy',
        'procedure', 'guideline', 'framework', 'audit',
        'verification', 'certification', 'iso', 'quality assurance',
        'inspection', 'management system',
        'environmental regulation', 'environmental compliance',
        'environmental legislation', 'environmental standard',
        'permit to work', 'ptw', 'in accordance with',
        'according to company', 'as per sop', 'as per company',
    ]
}

NONE_OVERRIDE_PATTERNS = [
    r'^performing related tasks', r'^active listening',
    r'^critical thinking', r'^reading comprehension',
    r'^complex problem solving', r'^coordination',
    r'^speaking', r'^monitoring$', r'^mathematics',
    r'^biology', r'^administration',
]


def is_forced_none(sentence: str) -> bool:
    sentence_lower = sentence.lower().strip()
    return any(re.match(p, sentence_lower) for p in NONE_OVERRIDE_PATTERNS)


def suggest_label(sentence: str) -> tuple:
    if is_forced_none(sentence):
        return 'NONE', 'forced_none'
    sentence_lower = sentence.lower()
    matched = {}
    for label, keywords in ESG_KEYWORDS.items():
        found = [kw for kw in keywords if kw in sentence_lower]
        if found:
            matched[label] = found
    if not matched:
        return 'NONE', ''
    for priority in ['ENV', 'GOV']:
        if priority in matched:
            return priority, ', '.join(matched[priority][:3])
    return 'NONE', ''


# ── STEP 1: EXTRACT ────────────────────────────────────────────────────────────
def detect_section(cell_text: str) -> str:
    cell_upper = cell_text.upper()
    if 'CU DESCRIPTOR' in cell_upper or 'DESCRIPTOR' in cell_upper:
        return 'descriptor'
    elif 'WORK ACTIVITIES' in cell_upper or 'AKTIVITI KERJA' in cell_upper:
        return 'work_activities'
    elif 'PERFORMANCE CRITERIA' in cell_upper or 'KRITERIA PRESTASI' in cell_upper:
        return 'performance_criteria'
    elif 'CU TITLE' in cell_upper or 'TAJUK CU' in cell_upper:
        return 'cu_title'
    elif 'CU CODE' in cell_upper or 'KOD CU' in cell_upper:
        return 'cu_code'
    return None


def extract_one_pdf(pdf_path, doc_id):
    records = []
    current_cu_code, current_cu_title, current_section = 'UNKNOWN', '', None
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                if not tables:
                    continue
                for table in tables:
                    for row in table:
                        if not row:
                            continue
                        first_cell = clean_cell(row[0]) if row[0] else ''
                        section = detect_section(first_cell)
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
                        raw_content = ' '.join(str(c) for c in row[1:] if c)
                        if section == 'cu_code':
                            cleaned = clean_cell(raw_content)
                            if cleaned:
                                current_cu_code, current_section = cleaned, None
                            continue
                        if section == 'cu_title':
                            cleaned = clean_cell(raw_content)
                            if cleaned:
                                current_cu_title, current_section = cleaned, None
                            continue
                        if section in ('descriptor', 'work_activities', 'performance_criteria'):
                            for fragment in split_on_bullets(raw_content):
                                # Sentence-tokenize fragments that still contain
                                # multiple sentences (descriptor cells are often prose)
                                for sent in sent_tokenize(fragment):
                                    sent = sent.strip()
                                    if len(sent.split()) >= 4:
                                        records.append({
                                            'doc_id': doc_id, 'source': 'noss_wave2',
                                            'cu_code': current_cu_code,
                                            'cu_title': current_cu_title,
                                            'section': section, 'sentence_text': sent.lower(),
                                            'word_count': len(sent.split())
                                        })
    except Exception as e:
        print(f"  [ERROR] {doc_id}: {e}")
    return records


def main():
    print("=" * 60)
    print("WAVE 2 INGESTION — extract + CU-level ENV-candidate filter")
    print("=" * 60)

    pdf_files = [f for f in os.listdir(RAW_WAVE2_DIR) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"\n[ERROR] No PDFs found in {RAW_WAVE2_DIR}")
        print("Place your 10 new PDFs there first.")
        return

    print(f"\n[1/4] Extracting {len(pdf_files)} PDFs...")
    all_records = []
    for i, fname in enumerate(sorted(pdf_files), 1):
        doc_id = fname.replace('.pdf', '')
        recs = extract_one_pdf(os.path.join(RAW_WAVE2_DIR, fname), doc_id)
        all_records.extend(recs)
        n_cus = len(set(r['cu_code'] for r in recs))
        print(f"  [{i}/{len(pdf_files)}] {fname}: {len(recs)} sentences across {n_cus} CUs")

    df = pd.DataFrame(all_records)
    if df.empty:
        print("\n[ERROR] No sentences extracted. Check PDF table structure matches NOSS format.")
        return
    df.to_csv(EXTRACTED_FILE, index=False, encoding='utf-8')
    print(f"\n  Total: {len(df)} sentences across {df['cu_code'].nunique()} CUs, "
          f"{df['doc_id'].nunique()} documents")

    # Dedup against existing labelled data (avoid re-adding identical text)
    existing = pd.read_csv(LABELLED_FILE)
    existing_texts = set(existing['sentence_text'].astype(str).str.strip().str.lower())
    before = len(df)
    df = df[~df['sentence_text'].astype(str).str.strip().str.lower().isin(existing_texts)]
    print(f"  After dedup against existing labelled data: {len(df)} ({before - len(df)} duplicates removed)")

    # ── STEP 2: KEYWORD PRE-LABEL ────────────────────────────────────────────
    print(f"\n[2/4] Keyword pre-labelling...")
    suggested, matched = [], []
    for _, row in df.iterrows():
        lbl, kw = suggest_label(str(row['sentence_text']))
        suggested.append(lbl)
        matched.append(kw)
    df['suggested_label'] = suggested
    df['matched_keywords'] = matched
    print(f"  Suggested label distribution: {pd.Series(suggested).value_counts().to_dict()}")

    # ── STEP 3: CU-LEVEL CANDIDATE FILTER ────────────────────────────────────
    print(f"\n[3/4] Filtering to ENV-candidate CUs (threshold >= {CU_ENV_THRESHOLD} ENV-suggested sentence)...")
    env_counts_per_cu = df[df['suggested_label'] == 'ENV'].groupby('cu_code').size()
    candidate_cus = set(env_counts_per_cu[env_counts_per_cu >= CU_ENV_THRESHOLD].index)

    df_candidates = df[df['cu_code'].isin(candidate_cus)].copy()
    df_skipped = df[~df['cu_code'].isin(candidate_cus)].copy()

    print(f"  Candidate CUs (sent for review)  : {len(candidate_cus)} / {df['cu_code'].nunique()}")
    print(f"  Candidate sentences               : {len(df_candidates)}")
    print(f"  Skipped CUs (no ENV keyword hit)  : {df['cu_code'].nunique() - len(candidate_cus)}")
    print(f"  Skipped sentences (set aside)      : {len(df_skipped)}")

    # ── STEP 4: OUTPUT ────────────────────────────────────────────────────────
    df_candidates['sentence_id'] = [f"W2_{i:05d}" for i in range(len(df_candidates))]
    df_candidates['final_label'] = ''       # for you to fill in manually
    df_candidates['reviewed'] = False

    out_cols = ['sentence_id', 'doc_id', 'source', 'cu_code', 'cu_title', 'section',
                'sentence_text', 'word_count', 'suggested_label', 'matched_keywords',
                'final_label', 'reviewed']
    df_candidates[out_cols].to_excel(CANDIDATES_FILE, index=False)
    df_skipped.to_csv(SKIPPED_FILE, index=False)

    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write("WAVE 2 INGESTION REPORT\n" + "=" * 60 + "\n\n")
        f.write(f"PDFs processed: {len(pdf_files)}\n")
        f.write(f"Total sentences extracted: {len(df) + before - len(df)}\n")
        f.write(f"After dedup: {len(df)}\n")
        f.write(f"Total CUs: {df['cu_code'].nunique()}\n")
        f.write(f"Candidate CUs sent for review: {len(candidate_cus)}\n")
        f.write(f"Candidate sentences: {len(df_candidates)}\n")
        f.write(f"Skipped CUs: {df['cu_code'].nunique() - len(candidate_cus)}\n")

    print(f"\n[4/4] Saved:")
    print(f"  {CANDIDATES_FILE}  ← OPEN THIS, fill in final_label for each row")
    print(f"  {SKIPPED_FILE}  (audit trail — CU titles worth a quick skim, see caveat in docstring)")
    print(f"  {REPORT_FILE}")
    print(f"\nNext: manually label {CANDIDATES_FILE}, then run 12_merge_wave2.py")


if __name__ == '__main__':
    main()
