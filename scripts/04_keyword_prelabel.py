import pandas as pd
import re

# Paths
INPUT_FILE  = 'fyp_green_classifier/data/preprocessed/sentences_refined.csv'
OUTPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_to_label.xlsx'

# ── ESG Keywords built directly from MGTC Green Job Guidelines (2024) ────────

ESG_KEYWORDS = {

    'ENV': [
        # ── MGTC Definition keywords ──────────────────────────────────────
        'preservation', 'conservation', 'restoration', 'sustainable',
        'sustainability', 'environment', 'environmental', 'ecosystem',
        'natural resources', 'biodiversity', 'ecological',

        # ── Energy Sector (MGTC Indicator) ───────────────────────────────
        'renewable energy', 'solar', 'solar pv', 'biogas', 'hydro',
        'hydrogen', 'geothermal', 'wind energy', 'wind power',
        'waste to energy', 'biofuel', 'biodiesel',
        'sustainable aviation fuel', 'saf',
        'energy efficiency', 'energy efficient', 'energy audit',
        'energy management', 'energy conservation', 'energy saving',
        'energy performance contracting', 'energy service company',
        'energy saving system', 'clean energy', 'low carbon',
        'carbon neutral', 'net zero', 'decarbonisation',
        'fossil fuel', 'alternative energy', 'alternative fuel',

        # ── Transportation Sector (MGTC Indicator) ────────────────────────
        'electric vehicle', 'ev charging', 'electric vehicles',
        'energy-efficient vehicle', 'eev', 'alternative fuel vehicle',

        # ── Manufacturing Sector (MGTC Indicator) ─────────────────────────
        'green technology', 'green product', 'green manufacturing',
        'green practice', 'rainwater harvesting', 'water conservation',
        'solar panel', 'organic fertilizer', 'biofuel', 'biomass',

        # ── Building Sector (MGTC Indicator) ──────────────────────────────
        'green building', 'sustainable construction',
        'green building design', 'green building certification',
        'low carbon city', 'energy-efficient construction',
        'construction waste reduction', 'recycled construction',
        'green building facility',

        # ── Waste Sector (MGTC Indicator) ────────────────────────────────
        'recycling', 'recycl', 'waste treatment', 'waste management',
        'incineration', 'composting', 'landfill', 'leachate',
        'sewerage treatment', 'industrial effluent', 'effluent treatment',
        'waste reduction', 'waste disposal', 'waste sorting',
        'waste collection', 'material recovery', 'waste to wealth',
        'environmental clean-up', 'remediation', 'biodegradable',
        'wastewater', 'solid waste',

        # ── Water Sector (MGTC Indicator) ─────────────────────────────────
        'water treatment', 'water quality', 'water efficiency',
        'water reclamation', 'greywater', 'stormwater',
        'rainwater', 'water resources', 'water ecosystem',
        'river cleaning', 'drought management', 'water supply',
        'wetlands', 'water conservation',

        # ── Others Sector (MGTC Indicator) ────────────────────────────────
        'carbon accounting', 'carbon emission', 'greenhouse gas', 'ghg',
        'carbon footprint', 'carbon dioxide', 'co2',
        'green financing', 'green investment', 'green procurement',
        'forest conservation', 'deforestation', 'reforestation',
        'smart farming', 'integrated farming', 'organic farming',
        'sustainable forestry', 'sustainable agriculture',
        'sustainable fisheries', 'climate change', 'climate adaptation',
        'pollution', 'pollutant', 'contamination',
        'open combustion', 'land degradation', 'coastal management',

        # ── MGTC Scope and Field keywords ─────────────────────────────────
        'ghg emission', 'emission reduction', 'carbon sink',
        'renewable', 'green lifestyle', 'resource efficiency',
        'circular economy', 'zero waste', 'green skills',
        'environmental impact', 'environmental protection',
        'environmental regulation', 'environmental sustainability',
        'environmental compliance',
    ],

    'SOC': [
        # ── MGTC General Indicator — Social ──────────────────────────────
        'safe working condition', 'safety standard',
        'social representation', 'social protection',
        'reasonable wage', 'fair wage', 'working hours',
        'diversity', 'inclusion', 'promote diversity',

        # ── Occupational Safety (dominant in NOSS/eMASCO) ────────────────
        'safety', 'safe', 'occupational safety', 'occupational health',
        'health and safety', 'safety protocol', 'safety procedure',
        'safety measure', 'hazard', 'risk assessment',
        'personal protective equipment', 'ppe',
        'accident', 'incident', 'emergency', 'first aid',
        'work safety', 'workplace safety', 'public safety',

        # ── Worker Welfare ────────────────────────────────────────────────
        'welfare', 'wellbeing', 'well-being', 'worker protection',
        'worker rights', 'employee rights', 'labour rights',
        'working condition', 'work environment', 'social responsibility',

        # ── Training and Skills Development ──────────────────────────────
        'training', 'technical training', 'non-technical training',
        'skills development', 'competency', 'capacity building',
        'upskill', 'reskill', 'knowledge transfer',
        'education and training', 'green skills training',

        # ── Community and Public Health ───────────────────────────────────
        'community', 'public health', 'health', 'social impact',
        'social benefit', 'equality', 'fair', 'human rights',
    ],

    'GOV': [
        # ── MGTC General Indicator — Governance ──────────────────────────
        'formal job', 'no employment of children',
        'compliance with integrity', 'governance laws',
        'avoid conflict of interest', 'ethical employment',
        'transparency of responsibility', 'accountability',

        # ── Compliance and Regulation (dominant in NOSS) ─────────────────
        'compliance', 'comply', 'regulation', 'regulatory',
        'legislation', 'legal requirement', 'legal', 'statutory',
        'act ', 'enforcement', 'standard operating procedure', 'sop',
        'organisation requirement', 'company requirement',
        'government requirement', 'regulatory requirement',

        # ── Reporting and Accountability ──────────────────────────────────
        'report', 'reporting', 'submitted', 'presented to management',
        'presented to top management', 'accountable',
        'transparent', 'approval', 'endorsed', 'documented',
        'recorded', 'monitoring and reporting',

        # ── Governance and Ethics ─────────────────────────────────────────
        'governance', 'ethics', 'ethical', 'integrity', 'policy',
        'procedure', 'guideline', 'framework', 'audit',
        'verification', 'certification', 'iso', 'quality assurance',
        'inspection', 'management system',

        # ── Environmental Compliance specifically ─────────────────────────
        'environmental regulation', 'environmental compliance',
        'environmental legislation', 'environmental standard',
        'carbon reporting', 'emission reporting',
    ]
}

# ── Sentences that should always be NONE ─────────────────────────────────────
# These patterns catch common false positives
NONE_OVERRIDE_PATTERNS = [
    r'^performing related tasks',
    r'^active listening',
    r'^critical thinking',
    r'^reading comprehension',
    r'^complex problem solving',
    r'^coordination',
    r'^speaking',
    r'^monitoring$',
    r'^mathematics',
    r'^biology',
    r'^administration',
]


def is_forced_none(sentence: str) -> bool:
    """Check if sentence matches known noise patterns that should be NONE."""
    sentence_lower = sentence.lower().strip()
    for pattern in NONE_OVERRIDE_PATTERNS:
        if re.match(pattern, sentence_lower):
            return True
    return False


def suggest_label(sentence: str) -> tuple:
    """
    Scans a sentence for MGTC-aligned ESG keywords.
    Returns (suggested_label, matched_keywords_string).
    Priority order: ENV → SOC → GOV → NONE
    """
    # Force NONE for known noise sentences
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

    # Priority: ENV first (primary green signal per MGTC)
    for priority in ['ENV', 'SOC', 'GOV']:
        if priority in matched:
            return priority, ', '.join(matched[priority][:3])

    return 'NONE', ''


def run_prelabelling():
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} sentences")

    suggested_labels = []
    matched_keywords = []

    for _, row in df.iterrows():
        label, keywords = suggest_label(str(row['sentence_text']))
        suggested_labels.append(label)
        matched_keywords.append(keywords)

    df['suggested_label'] = suggested_labels
    df['matched_keywords'] = matched_keywords
    df['final_label']      = df['suggested_label']
    df['reviewed']         = False

    print(f"\nSuggested label distribution:")
    print(df['suggested_label'].value_counts().to_string())

    pct = df['suggested_label'].value_counts(normalize=True) * 100
    print(f"\nAs percentage:")
    print(pct.round(1).to_string())

    non_none = len(df[df['suggested_label'] != 'NONE'])
    print(f"\nSentences with ESG signal : {non_none}")
    print(f"Sentences with no signal  : {len(df) - non_none}")

    df.to_excel(OUTPUT_FILE, index=False)
    print(f"\nSaved to: {OUTPUT_FILE}")
    print(f"\nKey improvement: Keywords now aligned to MGTC Green Job Guidelines 2024")
    print(f"Sector-specific terms added: Energy, Transport, Manufacturing,")
    print(f"Building, Waste, Water, Others sectors")


if __name__ == '__main__':
    run_prelabelling()