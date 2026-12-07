"""
04_keyword_prelabel_new.py — Pre-label NEW sentences only

Reads:   fyp_green_classifier/data/preprocessed/sentences_refined_new.csv
Writes:  fyp_green_classifier/data/labelled/sentences_to_label_new.xlsx

This is what you manually label with MGTC criteria before merging.
Note: SOC class is dropped — system uses ENV/GOV/NONE only.
"""

import pandas as pd
import re
import os

INPUT_FILE  = 'fyp_green_classifier/data/preprocessed/sentences_refined_new.csv'
OUTPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_to_label_new.xlsx'

# ── MGTC-aligned ESG Keywords (same as 04_keyword_prelabel.py) ───────────────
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
    for pattern in NONE_OVERRIDE_PATTERNS:
        if re.match(pattern, sentence_lower):
            return True
    return False


def suggest_label(sentence: str) -> tuple:
    """Returns (suggested_label, matched_keywords_string). ENV > GOV > NONE."""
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


def run_prelabelling_new():
    print("=" * 60)
    print("STEP 4 (NEW) — KEYWORD PRE-LABELLING for new sentences")
    print("=" * 60)

    if not os.path.exists(INPUT_FILE):
        print(f"\n[ERROR] File not found: {INPUT_FILE}")
        print("Run 03_preprocess_new.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"\n  New sentences to pre-label: {len(df)}")

    suggested_labels = []
    matched_keywords = []

    for _, row in df.iterrows():
        label, keywords = suggest_label(str(row['sentence_text']))
        suggested_labels.append(label)
        matched_keywords.append(keywords)

    df['suggested_label'] = suggested_labels
    df['matched_keywords'] = matched_keywords
    df['final_label']      = df['suggested_label']  # ← YOU manually correct this column
    df['reviewed']         = False

    # ── Save to Excel for manual labelling ───────────────────────────────────
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Sentences to Label')
        ws = writer.sheets['Sentences to Label']

        # Freeze header and sentence_text column
        ws.freeze_panes = 'C2'

        # Auto-width for key columns
        ws.column_dimensions['A'].width = 14   # sentence_id
        ws.column_dimensions['B'].width = 20   # doc_id
        ws.column_dimensions['C'].width = 10   # source
        ws.column_dimensions['D'].width = 24   # cu_code
        ws.column_dimensions['E'].width = 12   # section
        ws.column_dimensions['F'].width = 75   # sentence_text  ← widest
        ws.column_dimensions['G'].width = 10   # word_count
        ws.column_dimensions['H'].width = 14   # suggested_label
        ws.column_dimensions['I'].width = 30   # matched_keywords
        ws.column_dimensions['J'].width = 14   # final_label  ← YOU edit this
        ws.column_dimensions['K'].width = 10   # reviewed

    dist  = df['suggested_label'].value_counts()
    pct   = df['suggested_label'].value_counts(normalize=True) * 100

    print("\n" + "=" * 60)
    print("STEP 4 (NEW) COMPLETE")
    print("=" * 60)
    print(f"\n  Suggested label distribution:")
    for label in ['ENV', 'GOV', 'NONE']:
        count = dist.get(label, 0)
        perc  = pct.get(label, 0)
        print(f"    {label:<5}: {count:>4} ({perc:.1f}%)")

    print(f"\n  ── WHAT TO DO NEXT ──────────────────────────────────────")
    print(f"  1. Open: {OUTPUT_FILE}")
    print(f"  2. Review the 'final_label' column (column J)")
    print(f"  3. Apply MGTC criteria to correct labels:")
    print(f"       ENV  = direct environmental work (Primary Action Verb rule)")
    print(f"       GOV  = compliance/SOP/PTW as primary action")
    print(f"       NONE = meta-descriptor, informational, admin")
    print(f"  4. Key NONE filters to apply:")
    print(f"       - 'describes the competency required to...' → NONE")
    print(f"       - 'the outcome of this competency is...'   → NONE")
    print(f"       - 'shall/should be able to...' (no ENV exception) → NONE")
    print(f"  5. When done → run 05_merge_labelled_new.py")
    print(f"\n  Saved → {OUTPUT_FILE}")


if __name__ == '__main__':
    run_prelabelling_new()
