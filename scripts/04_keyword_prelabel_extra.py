"""
04_keyword_prelabel_extra.py — Pre-label EXTRA sentences with MGTC keywords

PURPOSE:
    Applies keyword-based pre-labelling to sentences_refined_extra.csv.
    Produces sentences_to_label_extra.xlsx — the file you send to Claude
    for MGTC-grounded label review.

    The 'final_label' column starts as a copy of 'suggested_label'.
    Claude (or you) corrects final_label using the Primary Action Verb rule
    and MGTC sector indicators before running 05_merge_extra.py.

INPUT:
    fyp_green_classifier/data/preprocessed/sentences_refined_extra.csv

OUTPUT:
    fyp_green_classifier/data/labelled/sentences_to_label_extra.xlsx

KEYWORD LOGIC:
    ENV  — direct environmental work aligned to MGTC 2024 sector indicators
    GOV  — compliance / SOP / procedure-following as primary action
    NONE — meta-descriptors, admin, short activity titles with no ESG signal
    Priority: ENV > GOV > NONE (same as existing 04 scripts)

NEXT STEP:
    Send sentences_to_label_extra.xlsx to Claude for labelling.
    Claude fills in final_label column with ENV / GOV / NONE + reasoning.
    You spot-check borderline cases, then run 05_merge_extra.py.
"""

import pandas as pd
import re
import os

INPUT_FILE  = 'fyp_green_classifier/data/preprocessed/sentences_refined_extra.csv'
OUTPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_to_label_extra.xlsx'

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

# ── MGTC-aligned ESG Keywords (same as existing 04 scripts) ──────────────────
ESG_KEYWORDS = {

    'ENV': [
        # MGTC Definition keywords
        'preservation', 'conservation', 'restoration', 'sustainable',
        'sustainability', 'environment', 'environmental', 'ecosystem',
        'natural resources', 'biodiversity', 'ecological',
        # Energy Sector
        'renewable energy', 'solar', 'solar pv', 'biogas', 'hydro',
        'hydrogen', 'geothermal', 'wind energy', 'wind power',
        'waste to energy', 'biofuel', 'biodiesel', 'sustainable aviation fuel',
        'energy efficiency', 'energy efficient', 'energy audit',
        'energy management', 'energy conservation', 'energy saving',
        'energy performance contracting', 'clean energy', 'low carbon',
        'carbon neutral', 'net zero', 'decarbonisation', 'alternative energy',
        # Transportation
        'electric vehicle', 'ev charging', 'energy-efficient vehicle',
        # Manufacturing
        'green technology', 'green product', 'green manufacturing',
        'green practice', 'rainwater harvesting', 'water conservation',
        'solar panel', 'organic fertilizer', 'biomass',
        # Building
        'green building', 'sustainable construction', 'green building certification',
        'low carbon city', 'energy-efficient construction',
        # Waste
        'recycling', 'recycl', 'waste treatment', 'waste management',
        'incineration', 'composting', 'landfill', 'leachate',
        'sewerage treatment', 'industrial effluent', 'effluent treatment',
        'waste reduction', 'waste disposal', 'material recovery',
        'remediation', 'biodegradable', 'wastewater', 'solid waste',
        # Water
        'water treatment', 'water quality', 'water efficiency',
        'water reclamation', 'greywater', 'stormwater',
        'rainwater', 'water resources', 'water ecosystem',
        'river cleaning', 'drought management', 'water supply',
        'wetlands', 'raw water', 'water catchment', 'water intake',
        'water distribution', 'water treatment plant', 'water infrastructure',
        'water reticulation', 'riverbank', 'catchment area',
        'rainfall', 'river flow', 'water source',
        # Others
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
        'according to work procedure', 'according to sop',
        'according to standard', 'according to guidelines',
        'confirmed according to', 'obtained according to',
        'reviewed according to', 'verified according to',
        'produced according to', 'prepared according to',
    ]
}

NONE_OVERRIDE_PATTERNS = [
    r'^performing related tasks', r'^active listening',
    r'^critical thinking', r'^reading comprehension',
    r'^complex problem solving', r'^coordination',
    r'^speaking', r'^monitoring$', r'^mathematics',
    r'^biology', r'^administration',
    # Meta-descriptor patterns common in NOSS
    r'^(the person|this competency|this cu|this unit)',
    r'describes the competenc',
    r'describes the activit',
    r'describes the process',
]


def is_forced_none(sentence: str) -> bool:
    sentence_lower = sentence.lower().strip()
    for pattern in NONE_OVERRIDE_PATTERNS:
        if re.search(pattern, sentence_lower):
            return True
    return False


def suggest_label(sentence: str) -> tuple:
    """Returns (suggested_label, matched_keywords). Priority: ENV > GOV > NONE."""
    if is_forced_none(sentence):
        return 'NONE', 'forced_none_pattern'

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
            return priority, ', '.join(matched[priority][:5])

    return 'NONE', ''


def run_prelabelling_extra():
    print("=" * 65)
    print("STAGE 4 (EXTRA) — MGTC keyword pre-labelling for extra sentences")
    print("=" * 65)

    if not os.path.exists(INPUT_FILE):
        print(f"\n[ERROR] File not found: {INPUT_FILE}")
        print("Run 03_preprocess_extra.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"\n  Extra sentences to pre-label : {len(df)}")

    suggested_labels = []
    matched_keywords = []

    for _, row in df.iterrows():
        label, keywords = suggest_label(str(row['sentence_text']))
        suggested_labels.append(label)
        matched_keywords.append(keywords)

    df['suggested_label'] = suggested_labels
    df['matched_keywords'] = matched_keywords
    df['final_label']      = df['suggested_label']   # ← Claude/you correct this
    df['reviewed']         = False
    df['claude_reasoning'] = ''                       # ← Claude fills this in

    # ── Save to Excel with formatting ─────────────────────────────────────────
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Extra Sentences')
        ws = writer.sheets['Extra Sentences']

        ws.freeze_panes = 'G2'   # freeze up to sentence_text column

        col_widths = {
            'A': 16,   # sentence_id
            'B': 24,   # doc_id
            'C': 10,   # source
            'D': 26,   # cu_code
            'E': 22,   # section
            'F': 80,   # sentence_text  ← main column
            'G': 10,   # word_count
            'H': 16,   # suggested_label
            'I': 35,   # matched_keywords
            'J': 14,   # final_label  ← Claude edits this
            'K': 10,   # reviewed
            'L': 50,   # claude_reasoning  ← Claude fills
        }
        for col, width in col_widths.items():
            ws.column_dimensions[col].width = width

    # ── Stats ─────────────────────────────────────────────────────────────────
    dist = df['suggested_label'].value_counts()
    pct  = df['suggested_label'].value_counts(normalize=True) * 100

    print("\n" + "=" * 65)
    print("STAGE 4 (EXTRA) COMPLETE")
    print("=" * 65)
    print(f"\n  Suggested label distribution:")
    for label in ['ENV', 'GOV', 'NONE']:
        count = dist.get(label, 0)
        perc  = pct.get(label, 0.0)
        print(f"    {label:<5}: {count:>4} ({perc:.1f}%)")

    print(f"\n  ── WHAT TO DO NEXT ─────────────────────────────────────────")
    print(f"  1. Upload {OUTPUT_FILE} to Claude")
    print(f"  2. Claude reviews each row and fills:")
    print(f"       final_label     → ENV / GOV / NONE")
    print(f"       claude_reasoning → one-line MGTC justification")
    print(f"  3. You spot-check borderline cases (especially ENV vs GOV)")
    print(f"  4. Save the file, then run 05_merge_extra.py")
    print(f"\n  Saved → {OUTPUT_FILE}")


if __name__ == '__main__':
    run_prelabelling_extra()
